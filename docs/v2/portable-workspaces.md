# Create a portable Omni workspace

In the desktop Brain Library, open **Portable workspace → Create a portable copy**.
Select one ready, unloaded brain. **Include raw chat history, action arguments
and outputs** is checked by default for a complete saved archive. Uncheck it
to leave out those logs, the journal, temporary chat and replay data, working
memory pages, recovery copies and points, workspace files, generated artifacts
and tool data. This choice applies to both a new portable folder and a new
copy with a verified update. It does not change the original.

Either copy keeps learned memory and ordinary appearance and tool preferences.
Treat it as private, not anonymous. Omni does not copy the installation's
credential stores, browser session storage, device authority, or an empty
storage reservation.

Choose **Create portable folder** and pick a new folder on a writable filesystem. The runtime must match the
operating system and CPU architecture where it will run.

| Platform | Application source | Open the copied workspace |
| --- | --- | --- |
| Windows | Current packaged app or a compatible extracted Windows app directory | Run `Omni AGI Studio.exe` inside the workspace folder. See the [Windows details](windows-portable-workspace.md). |
| macOS | Current packaged app or the `Omni AGI Studio.app` extracted from a new Omni ZIP | Open the copied `Omni AGI Studio.app`. Keep it next to the workspace marker and saved-file folders. |
| Linux | Application directory inside the extracted Omni `.tar.gz`, containing `omni-agi-studio` | Launch `omni-agi-studio` from the workspace folder. AppImage files and installed Debian packages are not the portable input format. |

The package must declare the portable runtime protocol; earlier packages
without a receipt are not accepted. The macOS app stays a bundle: Omni writes
to its sibling `data/` directory, not inside the bundle. Create the macOS copy
on a Mac to preserve the bundle's native metadata. Use a filesystem
that supports executable bits and symlinks. Normal platform security and
runtime requirements still apply; this feature does not bypass Gatekeeper
or Linux's Electron sandbox requirements.

On first launch, choose **Prepare saved files**, then **Review destination**.
Check the RAM, storage and context shown for this device. If they fit, choose
**Approve this resource fit** and load the brain when you're ready. Preparation
preserves the original brain identity and leaves copied tool access inactive.
After quitting Omni, move the whole folder together: a new
location requires fresh device review, but does not overwrite newer saved
work with the original archive. Reconfigure device credentials separately.

## Update a portable workspace

The macOS and Linux copies verify their packaged files at startup and
destination approval. For a release with portable update recovery support, use
**Desktop updates → Download update → Install in place** to replace only the
runtime. Studio finishes saving before switching the launcher, and keeps the
same workspace, saved files, and destination approval. macOS requires a signed,
notarized release accepted by Gatekeeper and a volume that supports atomic
bundle exchange. Linux requires a local filesystem with executable bits,
symlinks and hard links. Recovery keeps the previous runtime, which takes
additional space.

In-place update authority is local to the approved device and path. To
move a workspace after updating, create a fresh portable copy first; an
in-place-updated runtime cannot boot from a new device or path without its
matching authority.

To install the verified download automatically in a new folder, save and
unload the brain you want to take with you. In **Brain Library → Portable
workspace → Create a portable copy**, select that brain and choose **Create
with verified [version] update**. Select a new folder outside the existing workspace.
Studio extracts and checks the update, then publishes a new sealed workspace
containing the selected saved brain. It does not move any other brains or change
the original runtime or data. Review the new destination before loading.

On macOS, automatic extraction requires a signed, notarized release accepted by
Gatekeeper. The **Save verified package** option remains available for manual
extraction to a separate writable local folder, then **Create portable folder**
with the extracted app. Do not overwrite the old workspace or extract the
package into it.

An application update and a brain backup serve different purposes. Keep a
separate private backup if you need to recover your saved work after losing the
drive. See [Backups and exports](USER_GUIDE.md#backups-and-exports).
