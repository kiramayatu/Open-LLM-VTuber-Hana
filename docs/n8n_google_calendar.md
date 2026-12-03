# Connecting n8n + Google Calendar (2-Way Reminders) to Open Anime Assistant

This guide sets up **100% free** self-hosted **n8n** + **Google Calendar** so you can:
1. Tell your anime assistant *"Remind me to join standup tomorrow at 9 AM"* → she creates a Google Calendar event via **MCP**.
2. Receive **proactive spoken reminders** from your anime assistant 10 minutes before an event starts via `POST /api/proactive/speak`.

---

## Step 1: Start Self-Hosted n8n (Free Community Edition)

```bash
docker compose --profile n8n up -d n8n
```
Open `http://127.0.0.1:5678` in your browser and create your local owner account.

---

## Step 2: Connect Google Calendar in n8n (Free Quota)

1. Go to [Google Cloud Console](https://console.cloud.google.com/) → create a project → enable **Google Calendar API**.
2. Under **APIs & Services → Credentials**, create an **OAuth 2.0 Client ID (Web application)**.
3. Copy the **OAuth Redirect URL** shown in n8n's Google Calendar credential screen into Authorized Redirect URIs.
4. Paste Client ID & Client Secret into n8n and sign in with your Google account (staying in *Testing* mode with your Gmail added as a Test User is 100% free).

---

## Step 3: Workflow A — Let Your Assistant Create & Read Reminders (MCP)

1. In n8n, create a new workflow and add an **MCP Server Trigger** node.
2. Attach **Google Calendar Tool** nodes to it (e.g., `Create an event`, `Get many events`).
3. Activate the workflow and copy its **Production MCP URL** (e.g. `http://127.0.0.1:5678/mcp/google-calendar`).
4. In **Open Anime Assistant → Settings → MCP & Integrations**:
   - Click **`+ Add MCP Server`** → choose **n8n MCP Server (Streamable HTTP / SSE)**.
   - Paste the URL (and optional Bearer header if you enabled auth in n8n).
   - Click **`Test & Discover Tools`** and check the tools you want to allow (e.g. `create_event`, `get_events`).

> **Want the assistant to delete or move reminders too?** Attach **Google Calendar Tool → `Delete an event`** (and/or `Update an event`) to the same MCP Server Trigger, set **Event ID** to *"Let the model define this parameter"* (✨), and for **Update an event** also click **Update Fields → `+ Add Field`** to add **Start**, **End** (and optionally **Summary**) with ✨ enabled on each. Save the workflow, then tick the new tools in **Test & Tools**. The assistant first finds the event ID with `Get many events`, then deletes/updates it.
>
> **n8n running in Docker but the assistant running on the host?** n8n reaches the host through `host.docker.internal`. On Linux, also add `extra_hosts: ["host.docker.internal:host-gateway"]` to the n8n service. If you use the built-in `--https` self-signed cert, enable **Ignore SSL Issues** in the HTTP Request node.

---

## Step 4: Workflow B — Proactive Spoken Reminders (`POST /api/proactive/speak`)

1. In n8n, create a second workflow with a **Google Calendar Trigger** node:
   - **Trigger On**: `Event Started` (or poll every 5 minutes for events starting in the next 10 minutes).
2. Add an **HTTP Request** node:
   - **Method**: `POST`
   - **URL**: `http://open-assistant:12393/api/proactive/speak` *(or `http://host.docker.internal:12393/api/proactive/speak` if running Open Anime Assistant outside Docker)*
   - **Headers**:
     - `Authorization`: `Bearer <your conf.yaml api_key>`
     - `Content-Type`: `application/json`
   - **JSON Body**:
     ```json
     {
       "message": "Upcoming calendar event: {{ $json.summary }} at {{ $json.start.dateTime }}",
       "source": "google_calendar",
       "mode": "in_character"
     }
     ```
     *(Use `"mode": "direct"` if you want her to read the exact message via TTS without LLM rephrasing.)*
3. Activate the workflow! If your browser tab is open, she speaks the reminder immediately; if you're away, it's queued and announced when you reconnect.

