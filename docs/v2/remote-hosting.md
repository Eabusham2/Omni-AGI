# Run a brain on a server

For an existing Google Cloud TPU VM, use the additive
[Google Cloud TPU host helper](google-cloud-tpu.md). It connects through these
same per-brain hosting and RCC controls; it does not create a paid instance.

Remote hosting lets you run a brain on your own server or a rented accelerator machine while using Studio on your desktop. The server supplies the RAM, supported GPU/TPU/LPU/NPU devices, storage, saved brain data and neural workers.

Each host opens in its own Studio window. Its library and resource controls belong to that server. Local and server resources are separate allocations.

## Choose where a brain runs

In setup or **Settings → Memory & storage**, open **Execution host**.

1. Change **Run this brain on** to **Server or accelerator rental**.
2. Choose a saved server, or open **Server connection settings → Add server**.
3. Enter a **Connection name**, **Server address** and **Access token**.
4. Choose **Save server connection**, then **Check connection**.
5. For a new brain, choose **Continue setup on server**. For an existing local brain, unload it and finish or stop its saved work, then choose **Copy to server & open**.

Copying keeps the original brain on your device and creates a private copy on the server. Review the server copy's RAM, accelerator, context and storage settings before loading it.

You can also open **Server-hosted brains** from Home and choose **Open server library**. Selecting a server alone does not copy, start or load a brain.

For a manually added server, install and start the host first. To rent a temporary GPU directly, use Modal instead.

### Start a Modal.com GPU session

1. On your desktop, install the [Modal Python SDK](https://modal.com/docs/guide) with Python 3.11 or newer and run `python -m modal setup` for your account. For a virtual environment, set `OMNI_MODAL_PYTHON` to the absolute path of its Python executable before starting the desktop app. The desktop needs access to secure credential storage.
2. Under **Execution host → Server or accelerator rental → Modal.com · GPU rental**, choose a GPU, RAM and time limit. Click **Choose package & review** and select a trusted Linux x64 (amd64) `.deb` for the same app and version as your desktop. The normal package prepares CUDA PyTorch on supported NVIDIA hosts. Allow extra time and disk space for the runtime download on each fresh server.
3. Review the file and resources before choosing **Start paid session**. This uploads the selected package to Modal, builds a remote image and starts a billable server with an encrypted connection. Your Modal login stays on this device. The server receives a new session credential. No brain or dataset is transferred until you choose one.
4. Open the server library, continue setup there, or copy an unloaded brain. Check the detected GPU in the remote workspace. The remote copy does not sync back automatically.
5. **Export to your device regularly.** [GPU sessions can be interrupted](https://modal.com/docs/guide/sandbox-resources), and their temporary storage is lost when they end. After exporting, close hosted windows, select the saved server on your desktop and choose **Stop Modal session**. Closing the app or removing a saved connection does not stop the rental. If startup or shutdown is interrupted, check the [Modal dashboard](https://modal.com/apps) before retrying.

### Groq online is separate advice

The collapsed **Groq online · optional assistant** section connects a selected
brain's separate assistant/reviewer to your Groq account. It reuses the existing
provider settings, model picker, context preview and saved advice history.
Create or select a brain before opening these controls. Nothing is sent merely
by expanding the section or opening its settings.

Groq's hosted model is not an Omni full-host server. It cannot supply RAM/VRAM
to your allocation or run your native brain through these controls. Your
execution host and its resource settings remain unchanged. See
[Separate assistant and pre-action reviewer](external-advice.md#groq-online).

## Prepare the server

Use the same Omni version as your desktop, a normal non-root account, persistent storage, and a supported runtime. Install Omni's application and neural-engine dependencies. Check the host's detected devices and execution backends before planning a large allocation.

The host runs the full Electron application with a hidden Studio window. Linux servers without a display need a virtual display, such as `xvfb-run`. Keep Electron's sandbox enabled.

Create a private directory and a new access-token file on the server. Substitute absolute paths appropriate to your installation:

```sh
install -d -m 700 /absolute/private/omni-host
node -e 'require("node:fs").writeFileSync(process.argv[1],require("node:crypto").randomBytes(48).toString("base64url"),{flag:"wx",mode:0o600})' /absolute/private/omni-host/token
```

The command refuses to overwrite an existing token. The token file must be a regular file owned by the application user, with no symbolic links and private permissions.

Start the installed application:

```sh
OMNI_REMOTE_HOST=1 \
OMNI_REMOTE_HOST_PORT=7820 \
OMNI_REMOTE_HOST_TOKEN_FILE=/absolute/private/omni-host/token \
xvfb-run -a /absolute/path/to/omni-agi-studio
```

Omit `xvfb-run -a` if the server already has a display. Port 7820 is the default. Keep the application's user-data directory and brain data on persistent storage.

Enter the token privately in Studio's **Access token** field. Do not place it in a shared document or repository.

## Connect through SSH

The host gateway listens on `127.0.0.1` only. An SSH tunnel gives your desktop a private route to it:

```sh
ssh -N -L 127.0.0.1:7820:127.0.0.1:7820 user@your-server
```

Keep that tunnel open. In Studio, use `http://127.0.0.1:7820` as the server address and the token created on the server. If you choose a different local tunnel port, use that port in Studio too.

HTTPS server addresses are also supported. An HTTPS reverse proxy must preserve the Authorization header, use `127.0.0.1` for the upstream Host header, and allow streamed responses without buffering. Keep the upstream gateway private and configure upload limits for the files you intend to transfer.

## Work with files and accounts

File pickers appear on your desktop. Selected files and folders are transferred to the server before the server uses them. Folder hierarchy is preserved. Completed transfers are checked against their byte counts and hashes.

Save dialogs choose a destination on your desktop. Exports are prepared on the server, downloaded and checked before the local file is committed. If a download is interrupted, the export may still exist on the server.

Transferred learning materials can remain referenced by saved tasks, so completed uploads remain on the server. Incomplete fragments are removed. Allow storage for retained source materials, exports and history as well as the brain itself.

Tools run on the host: its terminal, filesystem, desktop and sensors belong to the server. Provider accounts and operating-system device permissions also belong to that installation. Browser sign-in flows may need interactive setup on the server or explicit callback forwarding. Your desktop's camera, microphone and GPS are not automatically shared with the host.

## Disconnect, reconnect and stop work

Closing a Studio window or losing the tunnel does not stop server work. Use the operation's **Stop** control and wait for its acknowledged status.

After reconnecting, refresh saved state if Studio reports a gap in live events. If an action reports an uncertain outcome, inspect its retained result before submitting it again; the server may already have performed it.

**Remove connection** removes the saved address and token from this desktop. It does not delete brains or files on the server.

Closing Omni on your desktop does not stop a GPU rental or its billing. Shut down the rented machine through the provider when you are finished.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| Cannot connect | The host application and SSH tunnel are running, the address/port matches, and the access token is current |
| Cannot copy a local brain | The brain is unloaded and no active or pending storage operation blocks the copy |
| Server brain does not fit | Review its allocation against the server's detected RAM, GPUs and available storage |
| A transferred file is unavailable | Wait for the completed transfer receipt; a local desktop path is not a server path |
| Provider sign-in does not complete | Check the browser and callback setup on the server |
| Work status is uncertain after disconnect | Reopen the server workspace and inspect saved operation status before retrying |

For child-agent limits within a server allocation, see [Agents and self-forking](agent-forks.md).
