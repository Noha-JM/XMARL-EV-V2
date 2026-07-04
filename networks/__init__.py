"""
networks package — XMARL-EV V2.

Modules (built in Phase 8):
    policy_network    — PolicyNetwork (actor: obs → action distribution)
    value_network     — ValueNetwork (critic: obs → scalar value)
"""

from networks.policy_network import PolicyNetwork
from networks.value_network import ValueNetwork

__all__ = [
    "PolicyNetwork",
    "ValueNetwork",
]
