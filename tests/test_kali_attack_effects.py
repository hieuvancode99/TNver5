"""Phase 2 Verification: Real bounded IoT Gateway outage effects (all 7 stress classes) & Surgical Mitigation."""
from __future__ import annotations

import asyncio
import socket
import time

import httpx
import pytest

from edge_client.iot_gateway import IoTGateway


async def _raw_http_get(port: int, path: str = "/iot/status", timeout: float = 3.0) -> int:
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        r = await client.get(f"http://127.0.0.1:{port}{path}")
        return r.status_code


def test_slowloris_pool_exhaustion_503_and_surgical_mitigation():
    async def _run():
        gw = IoTGateway("client1", "smart_home", port=0, conn_pool_max=16)
        port = await gw.start()
        sockets = []
        try:
            # Baseline healthy check -> 200 OK
            assert await _raw_http_get(port, "/iot/status") == 200

            # Open 18 partial HTTP connections without terminating headers -> exhausts 16-slot pool
            for _ in range(18):
                r, w = await asyncio.open_connection("127.0.0.1", port)
                w.write(b"GET /iot/status HTTP/1.1\r\nHost: localhost\r\nX-Keep: a\r\n")
                await w.drain()
                sockets.append((r, w))
            await asyncio.sleep(0.35)

            tel = gw.get_telemetry()
            assert tel.conn_pool_pct >= 80.0

            # Verify REAL HTTP 503 Service Unavailable!
            status_under_load = await _raw_http_get(port, "/iot/status")
            assert status_under_load == 503

            # Activate Surgical Mitigation for slowloris on 127.0.0.1 -> reaps slow sockets immediately
            gw.add_mitigation("127.0.0.1", "Slowloris", confidence=0.98, mitigation_family="slowloris")
            await asyncio.sleep(0.15)

            # Even from the SAME IP (127.0.0.1), fast valid curl /iot/status now returns 200 OK!
            assert await _raw_http_get(port, "/iot/status") == 200
            assert gw.get_telemetry().mitigated_total > 0
        finally:
            for _, w in sockets:
                try:
                    w.close()
                except Exception:
                    pass
            await gw.stop()

    asyncio.run(_run())


def test_slow_post_body_exhaustion_and_mitigation():
    async def _run():
        gw = IoTGateway("client1", "smart_home", port=0, conn_pool_max=40, body_buffer_max=8)
        port = await gw.start()
        sockets = []
        try:
            for _ in range(9):
                r, w = await asyncio.open_connection("127.0.0.1", port)
                w.write(
                    b"POST /iot/telemetry HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4096\r\n\r\nabc"
                )
                await w.drain()
                sockets.append((r, w))
            await asyncio.sleep(0.3)
            assert gw.get_telemetry().body_buffer_pct >= 80.0

            gw.add_mitigation("127.0.0.1", "SlowPostBody", confidence=0.96, mitigation_family="slow_post")
            await asyncio.sleep(0.15)
            assert await _raw_http_get(port, "/iot/status") == 200
        finally:
            for _, w in sockets:
                try:
                    w.close()
                except Exception:
                    pass
            await gw.stop()

    asyncio.run(_run())


def test_credential_bruteforce_423_locked_and_mitigation():
    async def _run():
        gw = IoTGateway("client1", "smart_home", port=0)
        port = await gw.start()
        try:
            async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
                statuses = []
                for i in range(18):
                    r = await client.post(
                        f"http://127.0.0.1:{port}/iot/login",
                        json={"username": "admin", "password": f"wrong_{i}"},
                    )
                    statuses.append(r.status_code)
                assert 401 in statuses
                assert 423 in statuses
                assert gw.get_telemetry().account_locked is True

                # Activate Surgical BruteForce mitigation -> /iot/login blocked with 429, /iot/status 200 OK
                gw.add_mitigation("127.0.0.1", "BruteForce", confidence=0.99, mitigation_family="bruteforce")
                r_login = await client.post(
                    f"http://127.0.0.1:{port}/iot/login",
                    json={"username": "admin", "password": "wrong_again"},
                )
                assert r_login.status_code == 429
                assert gw.get_telemetry().account_locked is False
                assert (await client.get(f"http://127.0.0.1:{port}/iot/status")).status_code == 200
        finally:
            await gw.stop()

    asyncio.run(_run())


def test_udp_sensor_flood_drop_and_mitigation():
    async def _run():
        gw = IoTGateway("client1", "smart_home", port=0, udp_queue_max=64)
        port = await gw.start()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # Blast 300 UDP datagrams exceeding queue=64
            payload = b"sensor_burst_payload_0123456789"
            for _ in range(300):
                sock.sendto(payload, ("127.0.0.1", port))
            await asyncio.sleep(0.45)

            tel = gw.get_telemetry()
            assert tel.telemetry_drop_pct >= 35.0
            assert tel.cpu_load_pct >= 85.0

            # Activate UDP flood mitigation -> incoming UDP dropped at ingress before Sensor Queue
            gw.add_mitigation("127.0.0.1", "UDPFlood", confidence=0.97, mitigation_family="udp_flood")
            prev_mit = gw.mitigated_total
            for _ in range(50):
                sock.sendto(payload, ("127.0.0.1", port))
            await asyncio.sleep(0.15)
            assert gw.mitigated_total >= prev_mit + 40
            assert await _raw_http_get(port, "/iot/status") == 200
        finally:
            sock.close()
            await gw.stop()

    asyncio.run(_run())


def test_endpoint_fuzzing_injection_and_http_flood_mitigations():
    async def _run():
        gw = IoTGateway("client1", "smart_home", port=0)
        port = await gw.start()
        try:
            async with httpx.AsyncClient(timeout=3.0, trust_env=False) as client:
                # 1. Endpoint 404 fuzzing storm
                codes_404 = []
                for i in range(28):
                    r = await client.get(f"http://127.0.0.1:{port}/unknown_path_{i}")
                    codes_404.append(r.status_code)
                assert 404 in codes_404 and 429 in codes_404
                assert gw.get_telemetry().http_404_5s >= 25

                gw.reset_service_health(keep_mitigations=False)

                # 2. Malformed parser input / injection alerts on /iot/query -> HTTP 500
                codes_inj = []
                for _ in range(7):
                    r = await client.get(
                        f"http://127.0.0.1:{port}/iot/query",
                        params={"q": "test' OR '1'='1"},
                    )
                    codes_inj.append(r.status_code)
                assert all(c == 500 for c in codes_inj)
                assert gw.get_telemetry().injection_hits_5s >= 6

                gw.add_mitigation("127.0.0.1", "AppInjection", confidence=0.97, mitigation_family="injection")
                r_blocked = await client.get(
                    f"http://127.0.0.1:{port}/iot/query",
                    params={"q": "test' OR '1'='1"},
                )
                assert r_blocked.status_code == 403
                assert (await client.get(f"http://127.0.0.1:{port}/iot/status")).status_code == 200

                gw.reset_service_health(keep_mitigations=False)

                # 3. HTTP L7 burst flood -> HTTP 503 Overloaded
                codes_flood = []
                for _ in range(66):
                    r = await client.get(f"http://127.0.0.1:{port}/iot/telemetry")
                    codes_flood.append(r.status_code)
                assert 503 in codes_flood
                gw.add_mitigation("127.0.0.1", "HTTPFlood", confidence=0.95, mitigation_family="http_flood")
                assert (await client.get(f"http://127.0.0.1:{port}/iot/status")).status_code == 200
        finally:
            await gw.stop()

    asyncio.run(_run())
