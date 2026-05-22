.PHONY: help up down logs eval cli-dual cli-oss cli-frontier dashboard install clean

# ── Default ──────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "  AI Assistant Benchmark — Make Commands"
	@echo "  ──────────────────────────────────────────────────────"
	@echo "  make up            Start all services (Docker Compose)"
	@echo "  make down          Stop all services"
	@echo "  make logs          Tail logs from all services"
	@echo "  make eval          Run the LLM-as-Judge evaluation suite"
	@echo "  make cli-dual      Launch dual-chat CLI (both models)"
	@echo "  make cli-oss       Launch single-chat CLI (OSS only)"
	@echo "  make cli-frontier  Launch single-chat CLI (Frontier only)"
	@echo "  make dashboard     Open the web dashboard in browser"
	@echo "  make install       Install all Python deps locally"
	@echo "  make clean         Remove evaluation results"
	@echo ""

# ── Docker ───────────────────────────────────────────────────────────────────
up:
	@echo "🚀 Starting all services..."
	docker compose up --build -d
	@echo "✅ Services running:"
	@echo "   OSS Assistant  → http://localhost:5001"
	@echo "   Frontier       → http://localhost:5002"
	@echo "   Dashboard      → http://localhost:3000"

down:
	docker compose down

logs:
	docker compose logs -f

# ── Evaluation ───────────────────────────────────────────────────────────────
eval:
	@echo "🧪 Running evaluation suite..."
	@cd evaluation && python eval_runner.py
	@echo "📊 Results saved to evaluation/results.json"

# ── CLI ──────────────────────────────────────────────────────────────────────
cli-dual:
	python cli.py

cli-oss:
	python cli.py --single oss

cli-frontier:
	python cli.py --single frontier

# ── Browser ──────────────────────────────────────────────────────────────────
dashboard:
	@echo "Opening dashboard..."
	@open http://localhost:3000 2>/dev/null || xdg-open http://localhost:3000 2>/dev/null || echo "Visit http://localhost:3000"

report:
	@open docs/evaluation_report.html 2>/dev/null || xdg-open docs/evaluation_report.html 2>/dev/null || echo "Open docs/evaluation_report.html"

# ── Local install ─────────────────────────────────────────────────────────────
install:
	pip install flask flask-cors requests anthropic huggingface_hub gradio

# ── Cleanup ───────────────────────────────────────────────────────────────────
clean:
	rm -f evaluation/results.json
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
