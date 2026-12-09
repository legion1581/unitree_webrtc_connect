import asyncio
import logging
import time
from ..constants import DATA_CHANNEL_TYPE

# Client heartbeats go out every HEARTBEAT_INTERVAL seconds and the robot
# answers each one. The robot drops sessions whose client heartbeats stop
# arriving, but keeps the peer connection superficially alive — sends keep
# "succeeding" into the void. So staleness must be detected here, from the
# robot's answers: no response for HEARTBEAT_TIMEOUT seconds means the
# session is dead.
HEARTBEAT_INTERVAL = 2
HEARTBEAT_TIMEOUT = 7  # default: ~3 missed responses
LOOP_LAG_WARN = 1  # warn when our own timer fires this many seconds late

class WebRTCDataChannelHeartBeat:
    def __init__(self, channel, pub_sub, timeout=HEARTBEAT_TIMEOUT):
        self.channel = channel
        # Seconds without a robot response before the connection is declared
        # lost; None or 0 turns the watchdog off (heartbeats are still sent).
        self.timeout = timeout
        self.heartbeat_timer = None
        self.heartbeat_response = None
        self.publish = pub_sub.publish_without_callback
        self.on_timeout_callbacks = []
        self._last_response_mono = None
        self._next_send_mono = None
        self._grace_until_mono = None
        self._timed_out = False

    def _format_date(self, timestamp):
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(timestamp))

    def set_on_timeout_callback(self, callback):
        """Register a callback invoked with the seconds elapsed since the
        last robot response, once, when the robot stops answering heartbeats."""
        if callback and callable(callback):
            self.on_timeout_callbacks.append(callback)

    def start_heartbeat(self):
        """Start sending heartbeat messages every HEARTBEAT_INTERVAL seconds."""
        now = time.monotonic()
        # Baseline until the first real response, so the watchdog also fires
        # when the robot never answers at all.
        self._last_response_mono = now
        self._next_send_mono = now + HEARTBEAT_INTERVAL
        self._grace_until_mono = None
        self._timed_out = False
        self.heartbeat_timer = asyncio.get_event_loop().call_later(
            HEARTBEAT_INTERVAL, self.send_heartbeat
        )

    def stop_heartbeat(self):
        """Stop the heartbeat."""
        if self.heartbeat_timer:
            self.heartbeat_timer.cancel()
            self.heartbeat_timer = None

    def send_heartbeat(self):
        """Send a heartbeat message and check the robot is still answering."""
        now = time.monotonic()

        # Diagnostic: a late timer means the asyncio event loop was blocked —
        # while it is blocked no heartbeats reach the robot, and the robot may
        # drop the session in response.
        lag = now - self._next_send_mono if self._next_send_mono else 0
        if lag > LOOP_LAG_WARN:
            logging.warning(
                "Heartbeat sent %.1fs late — the asyncio event loop was blocked. "
                "Move heavy processing off the loop or the robot may drop the session.",
                lag,
            )
            # Heartbeats just resumed; give the robot a moment to answer them
            # before declaring the connection stale.
            self._grace_until_mono = now + 2 * HEARTBEAT_INTERVAL

        if self.channel.readyState == "open":
            current_time = time.time()
            formatted_time = self._format_date(current_time)
            data = {
                "timeInStr": formatted_time,
                "timeInNum": int(current_time)
            }
            self.publish(
                "",
                data,
                DATA_CHANNEL_TYPE["HEARTBEAT"],
            )

        # Schedule the next heartbeat BEFORE the timeout check: its callback
        # may call stop_heartbeat(), which must cancel this new timer — in the
        # reverse order the heartbeat would keep running after a detected loss.
        self._next_send_mono = now + HEARTBEAT_INTERVAL
        self.heartbeat_timer = asyncio.get_event_loop().call_later(
            HEARTBEAT_INTERVAL, self.send_heartbeat
        )

        self._check_response_timeout(now)

    def _check_response_timeout(self, now):
        if not self.timeout or self._timed_out or self._last_response_mono is None:
            return
        if self._grace_until_mono and now < self._grace_until_mono:
            return
        elapsed = now - self._last_response_mono
        if elapsed > self.timeout:
            self._timed_out = True
            logging.warning(
                "No heartbeat response from robot for %.1fs — connection is stale.",
                elapsed,
            )
            for callback in self.on_timeout_callbacks:
                try:
                    callback(elapsed)
                except Exception:
                    logging.exception("Heartbeat timeout callback failed")

    def handle_response(self, message):
        """Handle a received heartbeat message."""
        self.heartbeat_response = time.time()
        self._last_response_mono = time.monotonic()
        if self._timed_out:
            self._timed_out = False
            logging.warning(
                "Heartbeat response received again — robot recovered after a stale period."
            )
        else:
            logging.info("Heartbeat response received.")
