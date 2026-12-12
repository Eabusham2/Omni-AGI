# Omni AGI Studio v3

Build a personal AI, teach it from your own material, and keep working with it in one continuous conversation.

Omni AGI Studio is a desktop app for Windows, macOS, and Linux. Each **brain** is a saved OmniCortex model with its own learned state, conversation, files, and settings.

Omni is research software. You're training a new model, not opening a chat with a pretrained assistant. A new brain needs training, and its responses and generated media depend on its learning and available hardware.

[Get started](docs/v2/USER_GUIDE.md) · [Downloads](https://github.com/Eabusham2/Omni-AGI/releases) · [Documentation](docs/README.md)

## What you can do

- **Work in one conversation.** Attach a file, queue a follow-up, or steer a reply in progress. Turn on [Best Work](docs/v2/USER_GUIDE.md#ponder-best-work-and-active-mode) for difficult tasks: you can inspect or steer individual drafts, and only the selected draft can act on a tool request.
- **Code in VS Code.** Pair [Omni & Mangum SI Code](https://github.com/Eabusham2/Omni-Mangum-Code#connect) through **Settings → Phone companion → Pair a phone**. The sidebar mirrors your existing conversation. Approve workspace tools separately to share files and diagnostics.
- **Teach your brain.** Learn from text, documents, folders, datasets, images, audio, video, web sources, and skill bundles. Optional starter materials help you choose a first learning set.
- **Work with media.** Ask for images, audio, or video in chat, use voice calls and permitted camera or screen input, and save imagination recordings. These use the brain's native multimodal regions.
- **Personalize a brain.** In [Personalization → About you](docs/v2/USER_PROFILE.md), save preferences, files, notes from an Obsidian vault, or conversation exports from other AI apps. Choose which brains learn them. Linking a live vault is separate from importing notes.
- **Connect tools and watch for events.** Browse [Personalization → MCP Library](docs/v2/mcp.md#connector-library) for connectors, then choose what each brain may use. For example, ask it to [notify you when a GitHub workflow finishes](docs/v2/event-triggers.md#create-a-watch-in-chat) using a connected tool that can read the workflow.
- **Delegate work.** A native fork inherits the brain’s saved context and can merge its learning back. An external helper gets only the task by default. If it needs background, [choose what context to share](docs/v2/agents-and-model-connections.md#share-context-with-an-external-helper).
- **Keep and share your work.** Save a recovery point, export a brain as a `.omni` archive, or reopen an [interactive chart or mini-app](docs/v2/html-artifacts.md#use-an-artifact-in-chat) right where it appeared in chat.
- **Extend the app.** Import or create add-ons for tools, themes, panels, learning formats, and trusted backend features.

## Install

Choose the package for your operating system and processor from the [release downloads](https://github.com/Eabusham2/Omni-AGI/releases). This guide describes the source version. For the manual that matches an installer, open the repository at the tag shown on its release page.

| Platform | Package options |
| --- | --- |
| Windows | Installer or ZIP; x64 and ARM64 |
| macOS | DMG or ZIP; Apple Silicon (arm64) and Intel (x64) |
| Linux | AppImage, DEB, or tar.gz; x64 and arm64 |

Packaged desktop apps include their runtime. Node.js and Python are needed only when [running from source](docs/DEVELOPMENT.md). Leave disk space for your learning material, saved brains, and backups. Studio checks the available resources during setup.

To update, open **Updates → Check for updates**, then **Download update** and **Install update**. If your copy has no Updates button, use the release downloads. For an installation you keep on a removable drive, see [updating a portable workspace](docs/v2/portable-workspaces.md#update-a-portable-workspace).

Use a [paired browser, Android phone, iPhone, or iPad](docs/v2/mobile-companions.md) to continue the same conversation. The brain and its files stay on the Studio host; the companion doesn't need its own model.

## Start your first brain

1. Open Studio and follow the tour. Use **Fast play** or **Skip tutorial**, or reopen it later with **Guide**.
2. On Home, choose **Build a new brain** and give it a name.
3. Choose initial learning material. Studio includes lessons about its own tools and controls. You can add your files, downloadable starter selections, or optional **About you** material. Learning about a tool doesn't grant permission to use it.
4. In **Memory & storage**, choose an architecture from the table below. Use **Auto** to plan memory and storage, then review tool access. If Studio says the brain won't fit, increase the allocation or choose a smaller starting set. You can also [run it on a server](docs/v2/remote-hosting.md).
5. Choose **Create** and let initial learning finish.
6. Open the brain, review its fit when prompted, and start a conversation.

Have a saved brain already? Choose **Import brain** on Home and select its `.omni` file. Updating Studio doesn't retrain a ready brain. To teach it an updated manual, select that document in **Learn**.

For the complete walkthrough, see the [user guide](docs/v2/USER_GUIDE.md).

### Which architecture should I choose?

These are different ways to store and use what the brain learns, not intelligence ratings. **Auto** plans resources for the one you choose.

| Architecture | What distinguishes it |
| --- | --- |
| **Mini** | A compact LittleBit core with one starting size. Choose **0.10**, **0.30** (default), or **0.55** bits per weight. That's the packed weight size, not total RAM or save size. Learned state stays on CPU; eligible chat calculations can use a compatible GPU or AI accelerator. |
| **Basic** | Plain ternary connections with shared scales. Basic can adapt to the current input for one reply without saving that temporary adjustment. A separate learning mechanism helps protect important fast-weight memories when learning new material. |
| **Standard** | Adds 16 connection-strength levels, feedback between regions, and changes in how regions respond to input over time. |
| **Ultra** | Uses 26 connection-strength levels and six cortical-style processing roles. |

Basic, Standard, and Ultra size their starting core from the built-in lessons and selected initial material. A smaller RAM allocation doesn't silently give you a different architecture.

## Everyday controls

| Control | What it does |
| --- | --- |
| **Attach** | Gives the current task a copy of the selected files without starting a training job. |
| **Teach** or **`/teach`** | Puts a short fact in the current context and trains the brain on it. For example: `/teach The blue binder is on shelf three.` Use **Learn** if the fact exceeds 500 characters or won't fit in the remaining context. |
| **Learn** | Starts a learning task from material you choose, such as a folder of notes. Follow its progress in **Training & Evolution**. |
| **Nap** or **`/nap`** | Runs a one-time learning session on the same brain. Only temporary slots are recycled after transfer; established experts aren't reset. |
| **Queue** | Saves a message to send after the active reply. |
| **Steer** | Redirects the active reply. While it's running, hold Ctrl or ⌘ to switch the composer between **Steer** and **Queue**. |
| [**`/ask`**](docs/v2/USER_GUIDE.md#temporary-side-chats) | Opens a side chat from the same brain and context so you can explore a question without adding the exchange to the main conversation. |
| **Stop** | Requests the active work to stop and keeps completed output. |
| **Back** | Returns to the previous view while retaining the workspace. |
| **Unload** | Saves supported running state and releases the brain's runtime resources. |

Use **Training & Evolution** for ongoing learning, **Brain map** to explore recorded connections, **Tools & permissions** for access and integrations, and **Settings** for detailed configuration.

Use [**Appearance → Performance → Acceleration**](docs/v2/app-settings.md#acceleration) for optional speedups in local Omni chat, Best Work, and native agent forks. Turning it off keeps those features and ordinary learning available. It doesn't change device allocation or another model provider's inference settings.

To try a change you may want to undo, save a **Recovery Point** first. To combine learning from different brains, use **Merge** on Home: it creates a new brain from compatible parents of the same architecture and leaves the originals intact. See [backups and exports](docs/v2/USER_GUIDE.md#backups-and-exports).

## Your data and connections

Brain data is stored on the machine running it. A remote-hosted brain uses the selected server. Web tools, connected services, optional API assistants, and learning downloads contact their configured services when used.

Review access in **Tools & permissions**. Available policies let you turn a tool off, approve its actions, or allow it to run under the selected policy. Connections and operating-system permissions may require separate setup.

With **Omni interface settings**, you can ask a brain to adjust app preferences,
its settings, or plugins. You review changes that activate code or grant access;
the brain can't read your saved credentials.
See [settings through chat](docs/v2/app-settings.md).

A regular brain export can contain conversations, learned source material, files, and personal information. Keep private backups private and review any archive before sharing. Installation credentials and live access grants must be configured on the destination.

See [connections and tools](docs/v2/INTEGRATIONS.md), [backups and exports](docs/v2/USER_GUIDE.md#backups-and-exports), and [remote hosting](docs/v2/remote-hosting.md).

## Documentation

- [User guide](docs/v2/USER_GUIDE.md) — setup, conversation, learning, settings, and troubleshooting.
- [Learning guide](docs/TRAINING.md) — sources, progress, recovery, and teacher-assisted learning.
- [Skills as learning material](docs/v2/skill-learning.md) — `SKILL.md`, folders, ZIP, and `.skill` files.
- [Connections and tools](docs/v2/INTEGRATIONS.md) — services, permissions, and configuration.
- [Add-ons](docs/v2/plugins.md) — install, create, and manage extensions.
- [Mobile companions](docs/v2/mobile-companions.md) — use the same brain from a phone or tablet.
- [Developer setup](docs/DEVELOPMENT.md) — run from source, repository layout, and package commands.
- [All documentation](docs/README.md) — guides and technical references.

## Help and contact

For a problem, include your operating system, app version, what you were doing, and the visible error in a [GitHub issue](https://github.com/Eabusham2/Omni-AGI/issues). Keep API keys, pairing codes, private conversations, and brain archives out of public reports.

Developed by **Eabusham2 (Eyad Abushama)**. [GitHub](https://github.com/Eabusham2) · [eabusham2@gmail.com](mailto:eabusham2@gmail.com)

## License

See the [PolyForm Noncommercial License 1.0.0](LICENSE.md), [commercial licensing information](COMMERCIAL_LICENSE.md), and [third-party notices](THIRD_PARTY_NOTICES.md).

## Search keywords (ignore)

`experimental-ai`, `ai-research`, `continual-learning`, `local-ai`, `neural-networks`, `ternary-neural-networks`,
`spiking-neural-networks`, `stdp`, `liquid-neural-networks`, `fast-weights`, `associative-memory`, `recurrent-networks`,
`neural-plasticity`, `pytorch`, `python`, `electron`, `typescript`, `react`,
`desktop-app`, `windows`, `macos`, `linux`, `multimodal-learning`, `model-training`,
`checkpoints`, `model-forking`, `content-addressed-storage`, `model-context-protocol`, `mcp`, `tool-permissions`,
`plugin-sdk`, `sandboxed-artifacts`, `android-companion`, `ios-companion`, `streaming-archives`, `language-model`
