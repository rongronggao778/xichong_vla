"""Conservative client-side discard only; robot PHC freshness stays authoritative."""
import math


MAX_PREDICTION_ATTEMPTS = 3


def prediction_preflight(profile, metadata, capture_began_s, now_s):
    """Return an age upper bound when timing metadata is reliable, else None.

    Local capture duration includes the request, server capture and response.
    Subtracting only server capture time conservatively includes both network
    directions. Never compare robot and client absolute clock values.
    """
    if profile.get("execution_strategy") != "strict_fresh":
        return None
    values = [metadata.get("sensor_age_at_capture_end_ms"),
              metadata.get("capture_duration_ms"), capture_began_s, now_s]
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
           for value in values):
        return None
    age_end_ms, server_capture_ms, _, _ = values
    elapsed_ms = (now_s - capture_began_s) * 1000
    if elapsed_ms < server_capture_ms:
        return None
    configured_limit = profile.get("max_observation_age_ms")
    if type(configured_limit) not in (int, float) or not math.isfinite(configured_limit) or configured_limit <= 0:
        return None
    # Consume the executor's original validated profile; never alter its limit.
    # In particular H4's 750 ms and H8's existing 2000 ms remain distinct.
    limit = float(configured_limit)
    age_upper_bound_ms = age_end_ms + elapsed_ms - server_capture_ms
    return dict(age_upper_bound_ms=age_upper_bound_ms, limit_ms=limit,
                discard=age_upper_bound_ms > limit,
                method="capture_end_age_plus_local_elapsed_minus_server_capture",
                robot_freshness_check_required=True)
