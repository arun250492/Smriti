# Arun Kumar Singh – IsItMe? and Personal MCP 2.0

Arun built and released IsItMe?, an open-source outage-triage tool for ChatGPT, Claude and any MCP client. Asked "Is github.com down or is it just me?", it checks DNS, TLS certificates, HTTP responses and the status page of the hosting provider, and returns a verdict of ok, degraded or down with the likely cause and suggested fixes.

IsItMe? is written in Python 3.10+ on the MCP Python SDK 2.x and has 101 automated tests. It is released under the MIT licence, published on PyPI as personal-mcp-arun, listed in the MCP Registry, and runs at zero cost on the Render free tier. Arun submitted it to OpenAI's ChatGPT app directory.

IsItMe? ships as part of Personal MCP 2.0, an MCP server Arun built earlier for desktop-assistant tasks such as files, Gmail, Calendar and apps.
