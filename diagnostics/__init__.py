"""Q4SM-156 offline diagnostics vertical slice.

The service, CLI, stdio MCP server and React lab all share the versioned
registry in this package.  No real engine, GPU or model is launched.
"""

SCHEMA_VERSION = "diag.v1"
SERVICE_VERSION = "0.1.0"
SLICE_ID = "q4sm-156-offline-slice"
BASE_COMMIT = "ff8a798f2207a77572a54ae1150c9c9bb52c9cd1"
