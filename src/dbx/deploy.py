"""Register the agent in Unity Catalog and deploy it to a Model Serving endpoint.

    1. store_secret     the LLM API key from .env -> a Databricks secret (never in the model)
    2. log_and_register log the agent with MLflow (a HandbookAgent object plus our source
                        folders, a few hundred KB), and register it as a new version of
                        workspace.agentic_rag.handbook_agent
    3. deploy_endpoint  agents.deploy(): a serving endpoint (scale to zero) + a Review App

On the endpoint the agent runs with Databricks retrieval and SQL. It logs in with the
endpoint's own credentials, limited to the resources declared here (index, warehouse,
tables); the LLM key is read from the secret through an environment variable. The reranker
model (~90 MB, public) is downloaded from Hugging Face when the endpoint starts rather than
uploaded with the model: uploading it from a home connection is slow and can fail.
"""

from __future__ import annotations

from importlib.metadata import version

from dbx.load import CHUNKS_TABLE
from dbx.vector_index import index_name

MODEL_NAME = "handbook_agent"
ENDPOINT_NAME = "agentic-rag-agent"
SECRET_SCOPE = "agentic-rag"
SERVING_RERANKER_DIR = "/tmp/reranker"  # writable on the endpoint; filled on first use
# Copied into the model and put on the import path (paths are relative to the project root).
CODE_PATHS = ["src/agent", "src/config", "src/dbx", "src/retrieval", "src/tracking.py"]
HR_TABLES = ["departments", "employees", "pto"]
INPUT_EXAMPLE = {"input": [{"role": "user", "content": "What should I do if I lose my laptop?"}]}

# provider -> (env var the agent reads, secret key name)
LLM_KEYS = {"deepinfra": ("DEEPINFRA_API_KEY", "deepinfra_api_key"),
            "groq": ("GROQ_API_KEY", "groq_api_key")}
_PACKAGES = ["mlflow", "langgraph", "langchain-core", "langchain-openai", "databricks-sdk",
             "fastembed", "rank-bm25", "pydantic", "pydantic-settings"]


def registered_name(s) -> str:
    return f"{s.databricks_prefix}.{MODEL_NAME}"


def llm_key(s) -> tuple[str, str]:
    """(env var, secret key) for the configured LLM provider."""
    if s.llm_provider not in LLM_KEYS:
        raise ValueError(f"Deploying with LLM_PROVIDER={s.llm_provider!r} is not supported; "
                         f"use one of {sorted(LLM_KEYS)}")
    return LLM_KEYS[s.llm_provider]


def secret_ref(key: str, scope: str = SECRET_SCOPE) -> str:
    """How a serving endpoint refers to a secret in an environment variable."""
    return "{{secrets/" + scope + "/" + key + "}}"


def serving_env(s, warehouse_id: str) -> dict[str, str]:
    """Environment variables for the endpoint: the same settings as .env, minus local paths
    and with the API key replaced by a secret reference."""
    env_var, key = llm_key(s)
    return {
        "LLM_PROVIDER": s.llm_provider,
        "LLM_MODEL": s.llm_model,
        "LLM_REASONING_EFFORT": s.llm_reasoning_effort,
        "LLM_MAX_TOKENS": str(s.llm_max_tokens),
        env_var: secret_ref(key),
        "RETRIEVAL_PROVIDER": "databricks",
        "SQL_PROVIDER": "databricks",
        "DATABRICKS_CATALOG": s.databricks_catalog,
        "DATABRICKS_SCHEMA": s.databricks_schema,
        "DATABRICKS_WAREHOUSE_ID": warehouse_id,
        "DATABRICKS_VS_ENDPOINT": s.databricks_vs_endpoint,
        "RERANKER_CACHE_DIR": SERVING_RERANKER_DIR,
    }


def model_resources(s, warehouse_id: str) -> list:
    """What the endpoint may use. Databricks gives it credentials for exactly these."""
    from mlflow.models.resources import (
        DatabricksServingEndpoint,
        DatabricksSQLWarehouse,
        DatabricksTable,
        DatabricksVectorSearchIndex,
    )

    tables = [CHUNKS_TABLE, *HR_TABLES]
    return [
        DatabricksVectorSearchIndex(index_name=index_name(s)),
        DatabricksServingEndpoint(endpoint_name=s.databricks_embedding_endpoint),
        DatabricksSQLWarehouse(warehouse_id=warehouse_id),
        *[DatabricksTable(table_name=f"{s.databricks_prefix}.{t}") for t in tables],
    ]


def pip_requirements() -> list[str]:
    """The packages the agent needs at serving time, pinned to the versions tested here."""
    return [f"{p}=={version(p)}" for p in _PACKAGES]


def store_secret(w, s, log=print) -> str:
    """Copy the LLM API key from .env into a Databricks secret. Returns the secret's key."""
    env_var, key = llm_key(s)
    value = getattr(s, env_var.lower())
    if not value:
        raise RuntimeError(f"Set {env_var} in .env first")
    if SECRET_SCOPE not in {sc.name for sc in w.secrets.list_scopes()}:
        w.secrets.create_scope(SECRET_SCOPE)
        log(f"  created secret scope {SECRET_SCOPE}")
    w.secrets.put_secret(SECRET_SCOPE, key, string_value=value)
    log(f"  stored {env_var} as secret {SECRET_SCOPE}/{key}")
    return key


def log_and_register(s, warehouse_id: str) -> tuple[str, int]:
    """Log the agent to the Databricks experiment and register it in Unity Catalog.
    Returns (model URI, registered version)."""
    import os

    import mlflow

    from agent.responses_agent import HandbookAgent
    from tracking import use_tracking, with_store

    # Our pinned pip_requirements describe the serving environment. Without these, MLflow
    # would also bundle uv.lock (the whole dev project: Chroma, Streamlit...) and record the
    # names of unrelated API-key variables found in this shell.
    os.environ["MLFLOW_LOG_UV_FILES"] = "false"
    os.environ["MLFLOW_RECORD_ENV_VARS_IN_MODEL_LOGGING"] = "false"
    use_tracking(with_store(s, "databricks"))
    mlflow.set_registry_uri("databricks-uc")
    with mlflow.start_run(run_name=MODEL_NAME):
        info = mlflow.pyfunc.log_model(
            name="agent",
            # An object, not "models from code": from Windows, MLflow records the code file
            # as an absolute C:\... path that a Linux serving container can't open. The
            # object is pickled by reference (agent.responses_agent.HandbookAgent, found
            # via CODE_PATHS) and builds its graph on the first request.
            python_model=HandbookAgent(),
            code_paths=CODE_PATHS,
            pip_requirements=pip_requirements(),
            resources=model_resources(s, warehouse_id),
            input_example=INPUT_EXAMPLE,
            registered_model_name=registered_name(s),
        )
    return info.model_uri, int(info.registered_model_version)


def deploy_endpoint(s, model_version: int, warehouse_id: str):
    """Create or update the serving endpoint and its Review App (takes ~15 minutes)."""
    from databricks import agents

    return agents.deploy(
        registered_name(s), model_version,
        endpoint_name=ENDPOINT_NAME,
        scale_to_zero=True,  # no cost while idle; the first request after idle is slow
        environment_vars=serving_env(s, warehouse_id),
        tags={"project": "agentic-rag"},
    )
