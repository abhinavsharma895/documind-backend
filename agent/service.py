"""Run or resume the agent for one user, then save the finished exchange."""
import logging
import uuid
from functools import lru_cache

from fastapi import HTTPException
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from agent.graph import Context, build_graph
from api import chat_service

logger = logging.getLogger("documind.agent")


@lru_cache
def get_graph():
    """Paused runs are stored in Postgres, so they survive a server restart."""
    from database.connection import database_url

    pool = ConnectionPool(
        database_url.set(drivername="postgresql").render_as_string(hide_password=False),
        min_size=1, max_size=5,
        kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
        check=ConnectionPool.check_connection,
    )
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()
    return build_graph(checkpointer)


def _config(user_id, run_id):
    # user_id comes from the JWT, so nobody can resume another user's run
    return {"configurable": {"thread_id": f"{user_id}:{run_id}"}, "callbacks": [CallbackHandler()]}


def _run(graph, payload, db, user_id, run_id):
    config = _config(user_id, run_id)
    try:
        result = graph.invoke(payload, config, context=Context(db=db, user_id=user_id))
    except HTTPException:
        raise
    except Exception:
        logger.exception("Agent run failed")
        raise HTTPException(502, "The agent could not finish. Please try again.")

    if result.get("__interrupt__"):
        return {"status": "needs_input", "run_id": run_id, "interrupt": result["__interrupt__"][0].value}

    conversation_id = chat_service.save_exchange_for_user(
        db, user_id, result["question"], result["answer"], result.get("conversation_id"))
    route = result["plan"]["route"]
    logger.info("run=%s route=%s tools=%s", run_id, route, result["tools_used"])
    return {
        "status": "completed", "run_id": run_id, "conversation_id": conversation_id,
        "answer": result["answer"], "sources": result["sources"],
        "route": route, "tools_used": result["tools_used"],
    }


def start(db, user_id, question, conversation_id, document_ids, mode, allow_web):
    history = []
    if conversation_id:
        chat_service.get_user_conversation(db, user_id, conversation_id)  # 404 if not theirs
        history = [{"role": m.role, "content": m.content} for m in
                   chat_service.get_messages(db, conversation_id)[-chat_service.HISTORY_MESSAGES:]]
    state = {
        "question": question, "history": history, "mode": mode, "allow_web": allow_web,
        "conversation_id": str(conversation_id) if conversation_id else None,
        "document_ids": [str(i) for i in document_ids] if document_ids else None,
    }
    return _run(get_graph(), state, db, user_id, str(uuid.uuid4()))


def resume(db, user_id, run_id, answer, approved):
    graph = get_graph()
    snapshot = graph.get_state(_config(user_id, run_id))
    waiting = [i for task in snapshot.tasks for i in task.interrupts]
    if not waiting:
        raise HTTPException(409, "Nothing is waiting for your reply")
    if waiting[0].value["type"] == "web_approval":
        if approved is None:
            raise HTTPException(422, "Send 'approved': true or false")
        value = approved
    else:
        if not answer:
            raise HTTPException(422, "Send your choice in 'answer'")
        value = answer
    return _run(graph, Command(resume=value), db, user_id, run_id)