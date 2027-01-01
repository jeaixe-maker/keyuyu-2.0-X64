"""Linux MPRIS D-Bus 媒体播放状态传感器（听歌/看视频状态检测）。"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass


@dataclass
class MediaInfo:
    status: str = ""  # Playing | Paused | Stopped | ""
    player: str = ""
    title_local: str = ""
    artist_local: str = ""


class MprisSensor:
    async def _run(self, *args: str, timeout: float = 1.0) -> str:
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            return out.decode("utf-8", errors="replace").strip()
        except Exception:
            return ""

    async def poll(self) -> MediaInfo:
        services = await self._run("qdbus")
        if not services:
            return MediaInfo()
        players = [line.strip() for line in services.splitlines() if line.strip().startswith("org.mpris.MediaPlayer2.")]
        if not players:
            return MediaInfo()

        chosen: MediaInfo | None = None
        for svc in players[:6]:
            status = await self._run("qdbus", svc, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player.PlaybackStatus")
            if status not in ("Playing", "Paused", "Stopped"):
                continue
            player_name = svc.replace("org.mpris.MediaPlayer2.", "").split(".")[0]
            meta = await self._run("qdbus", svc, "/org/mpris/MediaPlayer2", "org.mpris.MediaPlayer2.Player.Metadata")
            title = ""
            artist = ""
            for line in meta.splitlines():
                if line.startswith("xesam:title:"):
                    title = line.split(":", 2)[-1].strip()
                elif line.startswith("xesam:artist:"):
                    artist = line.split(":", 2)[-1].strip()
            info = MediaInfo(status=status, player=player_name, title_local=title, artist_local=artist)
            if status == "Playing":
                return info
            if chosen is None:
                chosen = info
        return chosen or MediaInfo()
