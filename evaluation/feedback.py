"""Fixed-length feedback validation and bit accounting.

Planned components
------------------
validate_indices
    Verifies integer dtype, shape, and range 0 through 2**b - 1.

payload_bits
    Returns M * b bits for one CSI sample.

serialize_indices
    Serializes fixed-width integer indices without entropy coding.

deserialize_indices
    Recovers exactly M integer indices from the serialized payload.

Frozen feedback contract
------------------------
The payload is counted per CSI sample, not per batch.
No protocol header or channel-coding overhead is included.
No entropy coding, feedback errors, or erasures are modeled.

Primary operating point:

    M = 128
    b = 4
    payload = 512 bits = 64 bytes

Serialization and deserialization must round-trip every valid index
exactly, including non-byte-aligned bit depths.

No implementation is added until bit-level tests are approved.
"""
