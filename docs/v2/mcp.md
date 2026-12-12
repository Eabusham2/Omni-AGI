# Connect apps with MCP

MCP connects Omni AGI Studio to services and locally installed programs. A
connection can offer tools, documents, reusable prompts or an interactive App.
You choose which brains can use it and what each tool may do.

Open a brain's **Tools & permissions** page, then find **Connected apps & learning
→ Connected apps**. Account credentials stay on the device running the connection.

## Connector library

Open **Personalization → MCP Library** on the desktop to browse connectors even
without a brain open. **Browse MCP Library** under **Add an app or integration**
opens the same app-wide library. **Recommended** searches curated listings;
choose **Show all** to search the full indexed catalog. Filter by category or
open a listing to review its source, endpoint and setup instructions.

**Microsoft MCP Center** filters the library to Microsoft's public catalog,
including third-party servers. Matching endpoints appear once with their
sources. For public documentation and code examples, choose **Microsoft Learn**;
no sign-in is needed. For Outlook, Teams, OneDrive and SharePoint, choose
**Microsoft 365 Work IQ**. Your organization must enable it and approve access.
Use a delegated Work IQ token in **Advanced connection details** and replace
it when it expires. **Microsoft Playwright** uses a separately installed local
browser bridge.

**Browse M8ven** opens the [live trust index](https://m8ven.ai/mcp) in an
isolated window. With text in the search box, **Search M8ven** sends that
query (up to 100 characters) only when clicked. The index isn't copied into
the app. You can paste an `https://m8ven.ai/mcp/owner/repo` link into **Show all**
to find indexed matches for that GitHub repository. On eligible listings,
**Check on M8ven** sends the displayed public GitHub repository or npm package
to M8ven for a summary. It doesn't send saved credentials or authorize a
connector. A project grade doesn't verify a specific server deployment.
For access from chat, add **M8ven Tool Check** and review its tool permissions.

If you know the task but not the service name, enter a description and choose
**Find with helper model**. This optional search sends your query and shortlisted
public catalog entries to the global helper model selected in **Models**. It
does not share your profile, sign in to the connector or install anything.
Ordinary catalog search does not need a helper model.

For an eligible HTTPS listing, **Add app-wide** asks you to confirm the
endpoint. The saved connection starts disconnected and disabled. Open
**Connected apps** to enable it, sign in if needed, refresh its tools and review
which brains may use them. Package-only listings have no install button:
follow the provider's setup instructions if you choose to use one.

## Add a connection

1. Open **Add an app or integration**.
2. Search for a service and choose its setup template, or choose **Custom connection**.
3. Enter a **Connection name** and the service address or installed bridge executable.
4. Expand **Advanced connection details** if you need arguments, credentials or a
   different transport.
5. Leave **Add for all instances** checked to share the registration, or clear it
   for this brain only. **Exclude specific instances** lets you limit a shared
   connection.
6. Choose **Add connection**, then complete account sign-in if requested.
7. Use **Refresh** on the connection to discover its current features. Review the
   tool permissions before asking the brain to use them.

Selecting a setup template fills in the form. It does not install a local program,
sign in, grant tool access or perform a service action.

### Browse the premade catalog

Search in **Add an app or integration**. In addition to the built-in connection
templates, the catalog includes Notion, Linear, Atlassian Rovo, Sentry, Hugging
Face Hub, Context7, and Cloudflare Docs. Omni matches reviewed entries against
the [official MCP Registry](https://github.com/modelcontextprotocol/registry) and
[Docker's open MCP catalog](https://github.com/docker/mcp-registry). A connector
listed in both appears once, with links to both sources. If either index is
offline, the bundled templates still work. The catalog never runs registry
commands or installs packages. Ordinary library searches stay local.

You can also ask a brain to “find a Notion connector and set it up.” With its
**Omni interface settings** (`studio.configure`) permission, it can inspect
`mcp.catalog` (optionally with a query), then request `mcp.add-preset` using a reviewed remote preset ID and the
current `mcp.registry` settings fingerprint. Approving the request saves one copy
for that brain, without contacting the service or granting tools. Use **Account
connection** to authorize it if required, then **Refresh** to discover tools.
Installed local bridges and account credentials still use trusted setup.

### Connect Google Workspace

Choose **Connect Google Workspace** under **Add an app or integration**. Sign in
once in your browser and review Google's requested permissions for Gmail, Drive,
Docs, Sheets, Slides and Calendar. Only approved services connect. This does not
grant the brain tool permissions: each service still has its existing per-instance
switches and individual tool permissions.

The **Google Workspace account** panel manages the shared sign-in. Disconnecting
it signs out all six services in Omni. Turning off an individual service does not
sign out the others. This is separate from previously added Gmail or Calendar
connections. What the brain can do depends on the tools Google actually exposes,
your consent, and any administrator policy.

If Studio reports that Google sign-in is not configured, the installed build
does not have the Google OAuth client it needs. Changing tool permissions will
not fix that message. Use a build configured for Workspace, or follow the
[custom-build setup](../DEVELOPMENT.md#google-workspace-sign-in-for-a-custom-build)
if you maintain your own.

### Remote services

Choose **Streamable HTTP** and enter the MCP endpoint supplied by the service.
Use the full service address, not its ordinary website home page. If it accepts a
bearer token, enter that under **Advanced connection details**. For browser-based
account access, use **Account connection → Sign in** after adding the connection.

Omni also supports compatible HTTP/SSE servers through its HTTP transport. The
connection negotiates the protocol and features with the server.

### Local bridges

Choose **Local stdio** and enter the absolute path of an already installed
executable. Add each argument on a separate line. For example, a bridge that takes
a workspace argument might use:

```text
--workspace
/absolute/path/to/project
```

The executable path and arguments must match that bridge's own instructions.
Omni does not run a package-manager installer when a connection template is chosen.

If the bridge needs environment variables, expand **Credential environment** and
enter a JSON object with text values:

```json
{
  "SERVICE_API_KEY": "your-service-key"
}
```

Only the explicitly configured credential environment is supplied alongside the
allowed launch environment; unrelated app credentials are not inherited. A local
server runs with its process's operating-system access. A folder disclosure or an
Omni tool permission does not sandbox that program.

## Setup templates

The app includes these starting points. Their setup panels list prerequisites,
authentication requirements and provider documentation.

| Template | Intended use |
| --- | --- |
| GitHub | Repository, issue and pull-request tools available to your account. |
| GitHub · read-only server | The provider's read-only endpoint. |
| Microsoft Playwright | Browser automation through an installed local bridge. |
| Adobe Express Developer · docs and types | Adobe Express add-on developer documentation and TypeScript definitions. |
| Gmail · developer preview | The provider's preview mail integration, subject to its account and administrator setup. |
| Resend · mail service | Email and contact tools permitted by your Resend account. |
| Microsoft 365 Work IQ · tenant setup | Tools provided by an eligible Microsoft 365 tenant. |

Exact tools come from live discovery and the service's account policy. A template
does not make every advertised provider feature available. The Adobe Express
developer bridge does not control Creative Cloud applications; see
[Adobe connections](adobe-connected-apps.md) for Creative Cloud Libraries and PDF
services.

## Sign in and manage credentials

Open a remote connection's **Account connection** section and choose **Sign in**.
Omni opens your browser and waits for the provider to return to a local callback.
When sign-in completes, choose **Refresh** to discover the tools the account can use.

Some services require an eligible client registration. Under **Client configuration
· optional**, enter the values supplied by that provider:

- **Registered client ID** and, when required, **Client secret**.
- **Hosted client metadata** for a real client metadata document you control.
- **Registered loopback port** if the provider requires a specific callback port;
  otherwise leave it blank for automatic selection.

Omni supports compatible static public/confidential OAuth clients, advertised
dynamic public-client registration and hosted client metadata. Provider-specific
registration, scopes, tenant policy and nonstandard authentication may still need
setup outside Omni.

**Stop sign-in** closes a pending local login. **Disconnect account** removes local
authorization and requests provider revocation when available. A revocation error
means you may also need to remove access in the provider's account settings.

Use **Replace credentials** to replace or clear a bearer token or local bridge
environment without recreating the connection. A replacement environment replaces
all variables; include every value the bridge still needs. Stored secret values
are never shown back in the form. Replacing credentials stops the connection;
choose **Refresh** to reconnect.

Credentials use the separate encrypted store where the operating system supports
it. **This session only** means they are held in memory and must be entered again
after restart. Credentials are excluded from brain exports and capability-learning
documents.

## Choose which brains and tools have access

The controls apply together:

| Control | Scope |
| --- | --- |
| **MCP-based apps enabled on this device** | Master switch for all MCP connections on this installation. |
| **Allow MCP-based apps for [brain]** | Master switch for the current brain. |
| **App enabled** | Global switch for that connection. |
| **Default / On for this instance / Off for this instance** | Current brain's access to that connection. |
| Tool permission | Whether an individual operation is Off, Ask, Auto or Full. |

A disabled master or connection switch takes precedence over a brain's On choice.
Tool permissions are checked again when a request is sent, so a saved Full setting
cannot bypass disabled connection access.

Shared registrations default to all instances unless excluded. A new instance
inherits the last configured instance's shared-server selections when available;
otherwise it uses the server defaults. Instance-only connections stay with their
owner.

Turning a connection off cancels local pending requests, stops its local server
and removes callable schemas. It cannot undo a completed external action.
**Remove connection** also clears the saved credentials; the confirmation tells
you whether it affects this brain or all instances. Completed results remain in
history.

## Use connected features in chat

After connecting, expand **Available features** to see the discovered tools.
**Last discovered features** means the names are saved from an earlier connection;
refresh before relying on their availability.

Ask for the result you want, such as “Find the open issues in this repository” or
“Read this document from the connected service.” Omni uses the tool's current
permissions. Under Ask, review the exact operation and arguments before approving.

Connections can also expose resources, resource templates, prompts and completion
suggestions. Omni makes supported operations available through the tool system.
Remote prompt content is treated as service data; it cannot replace the brain's
instructions or grant new access.

Omni learns enabled capability documentation through its ordinary learning path.
A pending learning status does not block chat with a quiz. A learning receipt
records that the documentation was processed; it is not a guarantee that a brain
will choose every tool correctly. Disabled capabilities are not taught.

## Requests from a connected app

Some operations need additional input. **Connected app requests** shows the service
and exact request before anything is shared.

- **Forms:** fill in the requested fields and choose **Share reviewed response**.
  Use the provider's sign-in page for passwords, keys or payment credentials.
- **Browser links:** review the full destination, then choose **Open reviewed URL**.
  Opening it alone does not confirm that sign-in or the action finished.
- **Requests to ask your brain:** review or edit the task messages, then choose
  **Allow private inference**. This uses the current brain. Review, edit or withhold
  its generated text before sharing the response with the server.
- **App data:** review the content and choose **Queue reviewed App data** to make it
  available to the brain's task processing and learning.
- **App tool or network requests:** review the named action or declared origins
  in the host's approval card.

Choose **Decline** to refuse a request or **Cancel request** to end it. Waiting
does not automatically approve connected-app requests.

Sampling accepts supported text, image and audio inputs and returns text. Server
model preferences do not select a different model. A requested server system
prompt is shown for review but is not used as hidden instructions.

## Interactive Apps in chat

A tool result may include an interactive App. Open it from its chat action card.
It runs inside an isolated view and may ask for access to its declared network
origins or tools.

Apps support inline and fullscreen presentation when negotiated with the provider.
Fullscreen expands the same App within Studio; **Return to chat** restores its
inline placement. **Close** ends the view. Reopening creates a fresh view without
repeating the original tool action.

App contents and reviewed task data retain their source when saved with a brain.
Restored copies are dormant; they do not restore credentials, approvals or live
service sessions.

## Long-running remote tasks

For servers that support remote tasks, accepting work and finishing work are
separate states. A task may keep running at the provider after the local wait ends.

Open **Remote task history** in Connected apps to inspect saved tasks. When a
current authorized session is available, the task can offer:

- **Refresh remote status**
- **Read remote result**
- **Cancel remote task**

Each remote action uses the original tool and current permissions. **Stop waiting**
ends only Omni's local wait. To ask the provider to stop its work, use **Cancel
remote task** and check the returned status.

Saved history without current account authority remains readable but cannot
manage the remote task. Omni does not silently replay an uncertain request or
reattach a saved task to a different account.

## Folder disclosures and diagnostics

Expand a connection's **Filesystem disclosures and diagnostics** section to choose
folder names and URIs it may see.

Use **Choose folders…**, then **Review disclosure** for the current connection.
No home, brain or application folder is shared automatically. A disclosure tells
the server which roots were selected; it does not independently grant file access.
A retired connection needs a fresh disclosure review.

**Inspect current-session logs** shows bounded operational diagnostics with
sensitive fields redacted. These logs help troubleshoot the connection; they are
not added to chat, learning data or exported brain artifacts.

## Troubleshooting

| Problem | Next step |
| --- | --- |
| The connection is disabled | Check the device, brain, connection and instance-access controls. |
| Sign-in is needed | Open Account connection, check the provider's client/scopes requirements and sign in. |
| A local bridge will not start | Check its absolute executable path, one-argument-per-line input, installed dependencies and complete credential environment. |
| The tool list is empty | Refresh after signing in. A resource-only server may have no remote tools. |
| Only last discovered features are shown | Reconnect to validate the service's current capabilities. |
| An action timed out or its result is unknown | Check the provider or remote task status before repeating an action that could have taken effect. |
| Credential replacement failed | Read the error. If the prior credentials could not be restored, enter the full credentials again. |
| A subscription stopped | Reconnect, then explicitly subscribe again. Unload, disconnection and credential changes retire subscriptions. |
| An optional method is unsupported | Use a feature the connection actually advertises or check with its provider. |

## Compatibility reference

Omni negotiates MCP protocol revisions `2025-11-25`, `2025-06-18`,
`2025-03-26` and `2024-11-05`. It validates the server's negotiated capabilities
before exposing an operation. Recognizing a revision does not enable all optional
features in that revision.

| Area | Supported interface |
| --- | --- |
| Transport | Local stdio, Streamable HTTP with JSON/SSE, compatible legacy HTTP/SSE. |
| Tools | Discovery, input/output schemas, annotations, list changes and cancellation. |
| Resources | Lists, templates, reads, declared subscriptions and update notifications. |
| Prompts | Lists and retrieval as task data. |
| Completion | Prompt/resource argument suggestions with context and protocol limits. |
| Host services | Explicit roots disclosure, root-change notification and operational logging. |
| Elicitation | Reviewed primitive forms, string-enum multi-selects and URL requests. |
| Sampling | Reviewed current-brain text/image/audio input and reviewed text output. |
| Apps | `io.modelcontextprotocol/ui`, `text/html;profile=mcp-app`, protocol `2026-01-26`, inline/fullscreen presentation. |
| Tasks | Negotiated server-owned tool tasks in protocol `2025-11-25`. |

List APIs return one page at a time; cursors belong to their operation and live
connection. HTTP stream recovery resumes the response GET rather than resending
the original POST. An explicitly expired session can perform a new handshake;
an unknown action outcome is not automatically retried.

The App host does not provide picture-in-picture, raw device access or
view-exposed tools. Sampling does not provide sampling tools, video/generated-media
output or hidden server/all-server context. Client-receiver tasks and the separate
2026 Tasks draft are not supported. Services that require those features need a
different supported workflow.

## Protocol documentation

For server authors and administrators:

- [MCP transports and sessions](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)
- [Authorization](https://modelcontextprotocol.io/specification/2025-11-25/basic/authorization)
- [Initialization and capability negotiation](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle)
- [Resources](https://modelcontextprotocol.io/specification/2025-11-25/server/resources)
- [Prompts](https://modelcontextprotocol.io/specification/2025-11-25/server/prompts)
- [Completion](https://modelcontextprotocol.io/specification/2025-11-25/server/utilities/completion)
- [Server-owned tasks](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/tasks)
