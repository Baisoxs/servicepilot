# ServicePilot —— 统一命令入口
# 用法: make help

ifeq ($(OS),Windows_NT)
VENV_PY := .venv/Scripts/python.exe
else
VENV_PY := .venv/bin/python
endif

PYTHON  ?= $(if $(wildcard $(VENV_PY)),$(VENV_PY),python)
PORT    ?= 8000
COMPOSE ?= docker compose -f infra/docker-compose.yml

.DEFAULT_GOAL := help
.PHONY: help install dev web agent agent-w6 agent-mcp mcp-demo up down restart logs ps test lint fmt typecheck check clean

help:
	@echo "ServicePilot - available targets"
	@echo "  make install    install deps (incl. dev tools)"
	@echo "  make dev        run API locally with reload, port $(PORT)"
	@echo "  make web        run Streamlit UI locally, port 8501"
	@echo "  make agent      interactive W5 agent demo (terminal)"
	@echo "  make agent-w6   W6 LangGraph agent demo with step events (terminal)"
	@echo "  make agent-mcp  W7 agent demo with MCP tools loaded (terminal)"
	@echo "  make mcp-demo   list tools from MCP servers (service_tools + fetch)"
	@echo "  make up         start compose stack (api/postgres/redis/minio)"
	@echo "  make down       stop and remove compose stack"
	@echo "  make restart    restart compose stack"
	@echo "  make logs       follow compose logs"
	@echo "  make ps         show compose container status"
	@echo "  make test       run pytest"
	@echo "  make lint       ruff check + format check"
	@echo "  make fmt        ruff autofix + format"
	@echo "  make typecheck  mypy type check"
	@echo "  make check      lint + test (used by CI)"
	@echo "  make clean      remove caches"

install:
	$(PYTHON) -m pip install -e ".[dev,web]"

dev:
	$(PYTHON) -m uvicorn apps.api.main:app --reload --host 0.0.0.0 --port $(PORT)

web:
	$(PYTHON) -m streamlit run apps/web/app.py --server.port 8501

agent:
	$(PYTHON) scripts/w5_agent_demo.py

agent-w6:
	$(PYTHON) scripts/w6_agent_demo.py

agent-mcp:
	$(PYTHON) scripts/w7_mcp_demo.py --fetch

mcp-demo:
	$(PYTHON) scripts/w7_mcp_demo.py --list --fetch

up:
	$(COMPOSE) up -d --build

down:
	$(COMPOSE) down

restart:
	$(COMPOSE) down
	$(COMPOSE) up -d

logs:
	$(COMPOSE) logs -f --tail=100

ps:
	$(COMPOSE) ps

test:
	$(PYTHON) -m pytest -q tests

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

fmt:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

typecheck:
	$(PYTHON) -m mypy apps packages

check: lint test

clean:
	$(PYTHON) -c "import shutil,pathlib;[shutil.rmtree(p,ignore_errors=True) for p in ['build','dist','.pytest_cache','.ruff_cache','.mypy_cache','.coverage','htmlcov']]"
	$(PYTHON) -c "import pathlib,shutil;[shutil.rmtree(p) for p in pathlib.Path('.').rglob('__pycache__')]"
