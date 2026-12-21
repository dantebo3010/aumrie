"""Celery entry point: ``celery -A app.worker worker`` (with AUMRIE_TASK_MODE=celery)."""

from . import create_app

flask_app = create_app()
celery_app = flask_app.extensions["celery"]
