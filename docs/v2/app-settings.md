# Studio settings

## Desktop updates

Open **Updates** in the desktop title bar to see the installed version and
choose **Check for updates**. **Check for updates automatically** only checks:
Studio waits for you to download or install anything. When a release is
available for your installation, choose **Download update** and then the action
shown for the verified download. **Install update** can restart Studio or open
the system installer. If you're running a portable copy, see
[Update a portable workspace](portable-workspaces.md#update-a-portable-workspace)
for the in-place and separate-folder options.

## Acceleration

On supported Windows and Linux NVIDIA systems, the normal app prepares **CUDA PyTorch**
with Acceleration on. The first download uses about 1.9–4.2 GB of network data,
depending on the platform. Allow additional disk space for extraction. Look under
**Appearance → Performance** for progress. If you started work while it was downloading,
save your work and restart the app once it says ready. A running worker is never swapped.

Mini, Basic, Standard and Ultra can use CUDA for eligible training and inference
operations within your configured resource limits. A ready runtime does not imply
that every operation runs on the GPU. CPU-owned weights, optimizer steps, unsupported
arithmetic and operations without enough GPU memory can stay on CPU. Shared-memory
Spark devices keep their direct Mini chat support. Missing drivers, an offline
first launch or a failed download leave the bundled CPU worker available.

In **Appearance → Performance**, **Acceleration** is an installation-wide
switch for optional Omni runtime speedups. It applies to local Omni chat,
native self-forks, and eligible Best Work execution. It keeps your existing
CPU, GPU, or AI accelerator selection; an unavailable or unqualified fast
path is never required to run the selected brain. The switch also controls
Omni's optional stream framing for local HTTP and installed CLI helpers and
for the app-owned local GGUF teacher's structured server. With Acceleration on,
Studio can omit optional timing collection for verified teacher executables
that support it without changing the attributed source. With Acceleration off,
Studio can turn off documented CPU work-wait polling for that server. The
teacher keeps the same source validation and capture rules. Local servers that
Studio did not start and the models behind installed helper CLIs still own
their device, decoding and training settings.
Stop prevents Studio from accepting buffered helper output or tool proposals
from the stopped turn with either switch setting.

The choice applies to new operations. A running operation retains its
choice until its existing completion or safe pause boundary. Turning it off
skips optional accelerated routes without disabling the model's architecture,
learning or self-updates, device allocation, or resource and checkpoint
safeguards. It does not rewrite a brain or its saved state.

With Acceleration off, Ultra runs the same selected cortical work serially,
training inputs are prepared in order without background read-ahead, and
packed CPU and Metal operations use their baseline kernels on the selected
device where supported. This also keeps Best Work's branches and native
subagents available. Auto placement keeps the current device instead of
benchmarking alternatives. Explicit device choices and RCC admission still
apply, and the app can still display detected devices and existing readings.

With Acceleration on, eligible Standard regional and connected brains and
Ultra cortical brains can join private Best Work branches on their supported
backends. RCC determines how many lanes fit; remaining work stays queued.
The complete branch results, recurrent state and random draws must match the
ordinary path, and measured joined execution must be faster. Unsupported,
over-budget or slower combinations keep ordinary scheduling. Parallel branches
still stop before effects; only the selected continuation can execute tools.

## Ask a brain to change settings

Enable **Omni interface settings** in that brain’s **Tools & permissions**.
It starts at **Ask**. **Auto** and **Full** allow ordinary preference changes
without another app approval; code activation and access changes still require
review of the exact request.

You can ask naturally, for example:

- “Use the dark graphite appearance and a focused layout.”
- “Use the platform voice output for this brain.”
- “Show the current agent and RCC settings before changing them.”
- “Disable that plugin, or review a new version of it.”
- “Rename this MCP connection without disconnecting it.”

The model uses the same saved settings services as the interface. Current
revisions prevent stale changes from overwriting newer choices. Appearance,
layout, notifications, saved profiles and selected plugin themes synchronize
with the existing interface rather than replacing it.

`interface.open` can open Home, Conversation, Learn, Brain Map, Tools &
permissions, Connected apps, Brain settings, Models, Add-ons, Personalization,
or the Guide. `interface.notify` can show a short notice inside Omni. These
requests apply only to the currently focused brain. They do not send chat,
change settings, or click buttons inside a setup form.

## What it can configure

The installed settings catalog includes interface preferences, the current
brain’s editable configuration and RCC allocation, Active mode, Auto-load,
agent limits, voice, question timeouts, tool policies, approval
timeouts, personalization, linked-vault switches, DMA, recording preferences,
helper models, background residency, plugins, connection settings and the
Advanced execution controls.

Ordinary chat learning stays on for saved brains across all four architectures.
Turning off **Active mode** stops idle activity; it does not disable learning
from a conversation. The compatibility operation `brain.online-learning`
cannot turn chat learning off for a saved brain.

Plugins can be inspected, edited, enabled, disabled, version-selected and
configured for the current brain or installation. The review includes source,
current settings and proposed access. Creating a new plugin/tool still uses
the existing **Tool maker** permission and its exact-source approval.

Connection operations cover maps, basemaps, calendars, MCP, existing server
profiles, provider-model catalogs and configured Adobe connections. Secret
entry, OAuth consent, new authenticated identities and native file/folder
pickers stay in their trusted setup forms. The model does not receive saved
API keys, passwords or bearer tokens. Configuring a connection does not grant
its tools access or bypass operating-system permissions.

For a configured MCP server, the brain can request **Refresh** as
`mcp.refresh` using the current `mcp.registry` revision. This is a reviewed
connection action, not sign-in or a grant to use any discovered tools.

This capability does not rewrite private neural state, switch an existing
brain’s immutable architecture, or silently grant itself permissions. You can
explicitly approve an exact permission change; the model cannot approve it.

## Queued changes

Changes that need an idle neural owner queue behind the current reply or
native operation. The reply is not cancelled or restarted. **Queued** does not
mean **applied**. The activity card exposes the saved operation status and
recorded result. Source, permission, resource and ownership checks run again
before the actual effect. A restart does not silently replay an unfinished
settings change.

Advanced placement controls use the existing genuine device and proposal
checks; enabling this permission is not proof that a particular accelerator
is installed, qualified or faster.

## Operation discovery

`studio.configure` provides `catalog`, `inspect` and `change`. The catalog
returns registered operation IDs and can include their exact input schemas.
The model can request a prefix such as `interface.`, `brain.`, `plugins.` or
`mcp.` instead of receiving every setting in each context.

An ordinary interface change looks like:

```json
{
  "operation": "interface.update",
  "arguments": {
    "expectedRevision": 1,
    "patch": { "appearance": { "palette": "graphite" } }
  }
}
```

The revision must come from the actual current `interface.get` result. Other
operations use their advertised current revision, configuration hash or source
identity. Unknown operations and undeclared fields are rejected; this is not
an arbitrary JavaScript, IPC or filesystem runner.
