# About you

The optional **About you** profile in Omni AGI Studio lets you decide what
personal details to keep available for your brains.

## Save or edit your details

Choose **Personalization** in the title bar to open **About you** directly.
The same form remains available in Guide. All fields are optional:

| Field | What to enter |
| --- | --- |
| **Full name** | Your full name, if you want to share it. |
| **Preferred handle** | A username or handle you use. |
| **What should we call you?** | The name you prefer in conversation. |
| **Birthday** | A valid date that is not in the future. |
| **Gender** | Your own description, or leave it blank. |
| **Anything else you’d like it to know** | Personal notes, preferences, or a memory export from another AI. Formatting and line breaks are kept. |

Choose **Save about you** to save. Typing, moving to the next step, Fast play and
Skip do not save edits. Text fields allow up to 512 characters on one line.

The multiline notes box has no fixed content-size limit; available RCC and
storage still apply. **Import Obsidian vault…** adds the vault's text notes to
your draft without modifying the originals. Attachments and vault settings are
excluded. Review the draft, then choose **Save about you**.

**Exports from other AI interfaces…** accepts multiple ZIP exports at once,
including ChatGPT conversation exports. You can also choose JSON, Markdown or
plain-text exports. Their readable conversations and notes are added to the
same draft, keeping speaker labels so assistant replies are not presented as
facts you stated. Images, attachments and executable export viewers are not
imported. Review or edit the imported context, then choose **Save about you**.
The original exports stay unchanged, and no account connection is needed.

Saved export context follows the same Personalized build and
`/personalize` / `/repersonalize` flow as your other notes. Importing alone
does not start learning. If the files are unsupported, damaged or need more
available resources, the draft and saved profile stay unchanged.

To remove one field, leave it empty and save. To remove the saved profile,
choose **Clear saved details**, then **Yes, clear saved profile**.

## Files about you

Use **Attach files…** or **Attach folders…** in Personalization to add documents,
photos, audio, video, or other material about yourself. Select multiple items
if needed. The list shows each file or folder, its size and file count.

Selection stages private copies; the originals stay unchanged. Choose **Save
about you** to include them in the saved profile. **Remove** changes the draft
until you save. Closing or skipping the form discards unsaved selections, and
cancels an unfinished copy. There is no fixed file-count, folder-depth or
content-size limit; available RAM/storage and the ordinary learning requirements
still apply.

Saved files use the same ingestion pipeline as other initial training and Learn
materials, not a filename-only memory. Unsupported formats need an appropriate
parser and are not reported as learned. Attached programs are not executed just
because you selected them.

A folder attachment is a snapshot, not live access or permission to edit that
folder. The separate linked Obsidian vault controls provide live vault access.

If another window edited the profile, use **Reload saved profile (discard
edits)** to read the current values before making another change.

## Let a brain read your profile

Your saved profile belongs to this installation. Saving it alone does not add
those details to a brain's conversation or learning.

When creating a brain, **Personalized** is on by default to include the saved
details and files in initial learning. Switch it off to exclude them. The exact private snapshot used
for learning counts once toward the model-size and resource estimate, alongside
your other selected material. Later profile edits do not change a Build already
in progress. Chat opens after that initial learning finishes.

A brain can request them through the **About you** tool, `user.info` / `get`.
For a new non-personalized brain this permission starts **Off**, including under
Full Authority; you can explicitly enable it later. Personalized brains follow
the access choices you review during Build. The tool reads saved fields and file descriptions, not the files' contents; it cannot edit the
profile or fill in missing details from your accounts or computer.

Once a brain reads the profile, that information follows ordinary conversation
and learning behavior. It can become learned memory and be included in that
brain's private exports.

## Teach or refresh personal facts

Send **`/personalize`** or **`/repersonalize`** in the brain's chat to learn the
current saved About you details and files. Both commands do the same thing and
also work for a brain created with Personalized off. They start ordinary
learning with the existing RCC safeguards; they do not grant wider tool access.
The brain becomes personalized after that lesson succeeds.

When you open a personalized brain with a changed saved profile, Studio offers
to refresh it once for that version. Choose **Learn now** to start, or **Later**
to leave it unchanged. You can use either command whenever you are ready.
Unchanged facts do not produce repeated reminders, and opening a brain never
starts the lesson by itself.

The lesson uses a fixed copy of the details and files from when it starts. Edits made while
it runs are available to the next refresh. If no material is saved, Studio tells
you there is nothing to learn. Refreshing or clearing the profile does not
guarantee that previously learned facts are forgotten.

## Link a live Obsidian vault

In **Personalization → About you**, choose **Link Obsidian vault…** and select your vault
folder. This keeps a local connection instead of copying its notes into the
profile. **Import Obsidian vault…** remains the separate, one-time snapshot
option. Changing the linked folder switches off access for every brain until
you enable it again; unlinking never deletes the vault.

For a personalized brain, open its settings and tick **Live vault access**.
The switch appears only when a vault is linked and the brain is personalized.
It is saved separately for each brain; enabling one never enables another.
It is off until you choose it for that brain. An unpersonalized brain can first
use `/personalize` to learn its saved user facts.

The **Linked Obsidian vault** tool (`user.vault`) reads current saved text notes
and can create or edit notes in that vault. It also respects **Files** access.
With either permission set to **Ask**, reads and edits need the normal approval.
**Auto-sync saved vault notes** lives in About you and controls automatic learning
separately. For automatic updates, enable that switch, enable the particular
brain's live access, and set both Vault and Files permissions to **Auto** or
**Full**. Turning auto-sync off leaves explicitly permitted manual reads and
edits available. It never changes any brain's access checkbox. New installations
start with auto-sync off; existing enabled sync keeps its earlier behavior.
**Off** file/tool permissions, an unchecked per-brain switch, or unlinking blocks
that brain's vault access. Neither switch grants access to other folders.

Saved changes are watched and coalesced. Changed notes enter ordinary learning
at the next safe boundary, without stopping an ongoing reply or loading an
unloaded brain. Reopening a brain catches changes saved while it was unloaded.
RCC pressure or missing permissions leave updates waiting rather than silently
discarding them. Auto-sync skips notes whose original text, exact copied line,
or embedded copy of a known forgotten span matches Forgetting's saved hashes.
If a note exceeds the background scan's work allowance, Omni does not
auto-sync unverified text. It does not delete the original note,
detect paraphrases, or change manual vault access. Not every edit changes weights
immediately, and deleting a note does not unlearn it.

Before editing an existing note, the tool must read it and supply its exact
content hash. If Obsidian has saved a newer version, the write is refused; the
brain must reread it. Creating a note requires an explicitly absent target.
Hidden folders, plugins, links outside the vault and non-text attachments are
not executed or modified by this tool. Unsaved Obsidian editor text is not
available until Obsidian writes it to disk.

## Privacy and clearing

The profile is kept in Omni's private app data on this device, outside brain
directories. It is not automatically added as a profile file to a `.omni` export.
Vault links and access switches are also installation-local, not portable
authority. Notes actually read or learned follow the brain's normal history
and export rules, just like explicitly imported material.

Clearing the profile removes the currently saved fields. It does not erase
information already shared in a conversation, learned by a brain, exported or
saved in a backup. Keep those copies in mind when deciding what to share.

Return to the [user guide](USER_GUIDE.md).

### Cloud vaults and Git repositories

In **About you**, link a local vault folder, then open **Cloud sync and Git / GitHub**. Network transfers are manual; **Auto-sync** controls learning from saved local notes, not remote access. A brain's vault permissions remain separate. The desktop host owns these controls, not a model or mobile companion.

- **Obsidian Sync:** Install [official Obsidian Headless](https://help.obsidian.md/headless) (Node 22+; active Sync subscription). In your terminal run `ob login`, then `ob sync-setup --vault "Vault name" --path "/path/to/copy"` for a dedicated local copy, including the encryption password if requested. Link that copy and choose **Sync with Obsidian now**. For continuous sync, use `ob sync --continuous --path "/path/to/copy"` yourself instead of running the app's one-time sync concurrently. [Obsidian warns](https://help.obsidian.md/sync/headless) to back up first and never use desktop Sync and Headless Sync on the same device. If desktop Sync is already running, link its local folder instead and let Obsidian transfer changes. Do not combine Git and Obsidian Sync on one folder.
- **Git / GitHub:** Link an existing, ordinary Git checkout with its own `.git` directory. Inspect the branch and changes, stage visible Markdown/text note changes, commit locally, fast-forward a clean checkout or push committed history to the same-named branch of its HTTPS `origin`. Private GitHub repositories accept an optional fine-grained Contents token; it is used for one request and not saved. GitHub pushes share **the entire committed branch history**, including previously committed non-notes. Non-note or hidden staged files, unsupported remotes, linked worktrees, symlinks and conflicting histories require a separate Git client. No force pushes, automatic merging, hooks or shell commands. Use the existing GitHub / GitHub read-only MCP preset for broader GitHub repository, issue and pull-request access.
