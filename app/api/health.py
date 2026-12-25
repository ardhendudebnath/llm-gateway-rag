import asyncio
import logging

from fastapi import APIRouter, Depends, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api.deps import get_services
from app.core.container import Services

log = logging.getLogger(__name__)
router = APIRouter(tags=["ops"])

# How long a scrape waits for Redis. Prometheus drops the whole scrape after 5 s here, and losing
# every metric of this pod (and raising NexusGateApiDown) is worse than serving some of them stale.
SCRAPE_REDIS_SECONDS = 2.0


@router.get("/healthz", summary="Liveness: the process is up")
async def healthz() -> dict:
    return {"status": "ok"}


@router.get("/readyz", summary="Readiness: dependencies are reachable")
async def readyz(response: Response, services: Services = Depends(get_services)) -> dict:
    checks: dict[str, str] = {}
    for name, probe in (("redis", services.redis.ping), ("qdrant", services.rag.store.ping)):
        try:
            await probe()
            checks[name] = "ok"
        except Exception as e:
            checks[name] = f"error: {type(e).__name__}"
    ready = all(v == "ok" for v in checks.values())
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"status": "ready" if ready else "not_ready", "checks": checks}


async def _refresh_jobs(services: Services) -> None:
    """Queue depth and job counters live in Redis; read them at scrape time."""
    try:
        async with asyncio.timeout(SCRAPE_REDIS_SECONDS):
            await services.rag.jobs.refresh_metrics(services.settings.ingest_queue)
    except Exception:
        log.exception("could not refresh job metrics; serving the rest")


async def _refresh_breakers(services: Services) -> None:
    """Whether a circuit is open can change without this replica serving a request."""
    try:
        await services.router.refresh_metrics(within=SCRAPE_REDIS_SECONDS)
    except Exception:
        log.exception("could not refresh breaker metrics; serving the rest")


async def _refresh_rollout(services: Services) -> None:
    """Another replica may have published, changed or ended the canary."""
    try:
        async with asyncio.timeout(SCRAPE_REDIS_SECONDS):
            await services.rollout.refresh_metrics()
    except Exception:
        log.exception("could not refresh rollout metrics; serving the rest")


@router.get("/metrics", include_in_schema=False)
async def prometheus_metrics(services: Services = Depends(get_services)) -> Response:
    # Together, so that a Redis that hangs costs the scrape one wait and not three.
    await asyncio.gather(
        _refresh_jobs(services), _refresh_breakers(services), _refresh_rollout(services)
    )
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
