"""HTTP client for the external NapCat AV bridge."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from aiohttp import ClientSession, ClientTimeout

from .config import BridgeSection


class BridgeClient:
    def __init__(self, session: ClientSession, config: BridgeSection) -> None:
        self._session = session
        self._config = config
        self._base_url = config.base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {self._load_token()}"}

    def _load_token(self) -> str:
        token = os.getenv(self._config.token_env, "").strip()
        if token:
            return token
        if self._config.token_file:
            token_path = Path(self._config.token_file).expanduser()
            try:
                token = token_path.read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise RuntimeError(f"无法读取通话桥 Token 文件: {token_path}") from exc
        if not token:
            raise RuntimeError(
                f"通话桥 Token 为空；请设置 {self._config.token_env} 或 bridge.token_file"
            )
        return token

    async def _post_json(
        self,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        request_timeout = timeout or self._config.request_timeout_seconds
        async with self._session.post(
            f"{self._base_url}{path}",
            headers=self._headers,
            json=payload or {},
            timeout=ClientTimeout(total=request_timeout),
        ) as response:
            body = await response.json(content_type=None)
            if response.status >= 400:
                message = (
                    body.get("message")
                    if isinstance(body, dict) and body.get("message")
                    else f"HTTP {response.status}"
                )
                raise RuntimeError(f"通话桥请求失败 ({path}): {message}")
        return body if isinstance(body, dict) else {}

    async def current_call(self) -> dict[str, Any]:
        async with self._session.get(
            f"{self._base_url}/v1/calls/current",
            headers=self._headers,
            timeout=ClientTimeout(total=self._config.request_timeout_seconds),
        ) as response:
            response.raise_for_status()
            payload = await response.json()
        data = payload.get("data", {})
        return data if isinstance(data, dict) else {}

    async def join_group_call(
        self,
        group_id: str,
        *,
        group_name: str = "",
        invite_uids: list[str] | None = None,
        auto_open_mic: bool = True,
    ) -> dict[str, Any]:
        body = await self._post_json(
            "/v1/calls/group/join",
            {
                "groupId": str(group_id).strip(),
                "groupName": group_name.strip(),
                "inviteUids": list(invite_uids or []),
                "autoOpenMic": bool(auto_open_mic),
            },
        )
        data = body.get("data", {})
        return data if isinstance(data, dict) else {}

    async def leave_call(self) -> dict[str, Any]:
        return await self._post_json("/v1/calls/group/leave", {})

    async def get_group_room_info(self, group_id: str) -> dict[str, Any]:
        body = await self._post_json(
            "/v1/calls/group/info",
            {"groupId": str(group_id).strip()},
            timeout=max(self._config.request_timeout_seconds, 6.0),
        )
        data = body.get("data", {})
        return data if isinstance(data, dict) else {}

    async def set_mic(self, open_mic: bool, *, notify_server: bool = True) -> dict[str, Any]:
        body = await self._post_json(
            "/v1/calls/mic",
            {"open": bool(open_mic), "notifyServer": bool(notify_server)},
        )
        data = body.get("data", {})
        return data if isinstance(data, dict) else {}

    async def sync_group_policy(
        self,
        *,
        auto_accept_invites: bool,
        allowed_groups: list[str],
        auto_open_mic: bool,
    ) -> bool:
        try:
            async with self._session.post(
                f"{self._base_url}/v1/config/group-policy",
                headers=self._headers,
                json={
                    "autoAcceptInvites": bool(auto_accept_invites),
                    "allowedGroups": [str(g).strip() for g in allowed_groups if str(g).strip()],
                    "autoOpenMic": bool(auto_open_mic),
                },
                timeout=ClientTimeout(total=self._config.request_timeout_seconds),
            ) as response:
                return 200 <= response.status < 300
        except Exception:
            return False

    async def health(self) -> bool:
        try:
            await self.current_call()
        except Exception:
            return False
        return True
