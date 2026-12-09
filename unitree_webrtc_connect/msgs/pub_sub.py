import asyncio
import json
import time
import random
import logging
from ..constants import DATA_CHANNEL_TYPE
from .future_resolver import FutureResolver
from ..util import get_nested_field

class WebRTCDataChannelPubSub:

    def __init__(self, channel):
        self.channel = channel

        self.future_resolver = FutureResolver()
        self.subscriptions = {}  # Dictionary to hold callbacks keyed by topic
        # Set by UnitreeWebRTCConnection when the connection is detected dead;
        # publishing then fails at once instead of sending into the void.
        self.connection_lost_reason = None
    
    def run_resolve(self, message):
        self.future_resolver.run_resolve_for_topic(message)

         # Extract the topic from the message
        topic = message.get("topic")
        if topic in self.subscriptions:
            # Call the registered callback with the message
            callback = self.subscriptions[topic]
            callback(message)
        

    async def publish(self, topic, data=None, msg_type=None, timeout=None):
        """Publish a message and await the robot's response.

        `timeout` (seconds) raises TimeoutError when no response arrives in
        time. The default, None, waits for the response however long it takes:
        some requests are answered only when the action has finished (an As2
        dance replies after ~40 s). A dead connection does not hang the caller
        either way: once it is detected, every pending request fails with
        ConnectionError.
        """
        channel = self.channel
        future = asyncio.get_event_loop().create_future()

        self._raise_if_closed()

        message_dict = {
            "type": msg_type or DATA_CHANNEL_TYPE["MSG"],
            "topic": topic
        }
        # Only include "data" if it's not None
        if data is not None:
            message_dict["data"] = data

        # Convert the dictionary to a JSON string
        message = json.dumps(message_dict)

        channel.send(message)

        # Log the message being published
        logging.info(f"> message sent: {message}")

        # Store the future so it can be completed when the response is received
        uuid = (
            get_nested_field(data, "uuid") or
            get_nested_field(data, "header", "identity", "id") or
            get_nested_field(data, "req_uuid")
        )

        key = self.future_resolver.save_resolve(msg_type or DATA_CHANNEL_TYPE["MSG"], topic, future, uuid)

        if timeout is None:
            return await future
        try:
            return await asyncio.wait_for(future, timeout)
        except asyncio.TimeoutError:
            self.future_resolver.remove_future(key, future)
            raise TimeoutError(
                f"No response from robot within {timeout}s "
                f"(topic: '{topic}', type: '{msg_type or DATA_CHANNEL_TYPE['MSG']}')"
            )
    

    def _raise_if_closed(self):
        if self.connection_lost_reason:
            raise ConnectionError(f"WebRTC connection lost: {self.connection_lost_reason}")
        if self.channel.readyState != "open":
            raise ConnectionError("Data channel is not open")

    def publish_without_callback(self, topic, data=None, msg_type=None):
        """Fire-and-forget publish. Raises ConnectionError when the data
        channel is closed or the connection was detected as lost."""
        self._raise_if_closed()

        message_dict = {
            "type": msg_type or DATA_CHANNEL_TYPE["MSG"],
            "topic": topic
        }

        # Only include "data" if it's not None
        if data is not None:
            message_dict["data"] = data

        # Convert the dictionary to a JSON string
        message = json.dumps(message_dict)

        self.channel.send(message)

        # Log the message being published
        logging.info(f"> message sent: {message}")

    async def publish_request_new(self, topic, options=None, timeout=None):
        # Generate a unique identifier
        generated_id = int(time.time() * 1000) % 2147483648 + random.randint(0, 1000)
        
        # Check if api_id is provided
        if not (options and "api_id" in options):
            print("Error: Please provide app id")
            return asyncio.Future().set_exception(Exception("Please provide app id"))

        # Build the request header and parameter
        request_payload = {
            "header": {
                "identity": {
                    "id": options.get("id", generated_id),
                    "api_id": options.get("api_id", 0)
                }
            },
            "parameter": ""
        }

        # Add data to parameter
        if options and "parameter" in options:
            request_payload["parameter"] = options["parameter"] if isinstance(options["parameter"], str) else json.dumps(options["parameter"])

        # Add priority if specified
        if options and "priority" in options:
            request_payload["header"]["policy"] = {
                "priority": 1
            }

        # Publish the request
        return await self.publish(topic, request_payload, DATA_CHANNEL_TYPE["REQUEST"], timeout=timeout)
    
    def subscribe(self, topic, callback=None):
        channel = self.channel

        if not channel or channel.readyState != "open":
            print("Error: Data channel is not open")
            return
        
        # Register the callback for the topic
        if callback:
            self.subscriptions[topic] = callback

        self.publish_without_callback(topic=topic, msg_type=DATA_CHANNEL_TYPE["SUBSCRIBE"])

    def unsubscribe(self, topic):
        channel = self.channel

        if not channel or channel.readyState != "open":
            print("Error: Data channel is not open")
            return

        self.publish_without_callback(topic=topic, msg_type=DATA_CHANNEL_TYPE["UNSUBSCRIBE"])

    