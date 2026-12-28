"""Opt-in typed GymEnv commands and Python error classes for paused Player-1.

This adapter returns the regular PlayGrad state. It needs the Playwright SDK to
raise the real browser client exception type, but starts no browser.
"""

from .player_episode import Episode


class GymEpisode(Episode):
    """Require the GymEnv command envelope. See notices/Player-1.txt."""

    _typed_only = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, errors="playwright", **kwargs)
