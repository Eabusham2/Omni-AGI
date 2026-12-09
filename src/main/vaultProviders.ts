import * as disk from "node:fs/promises";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { homedir } from "node:os";
import { basename, delimiter, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import git, { type HttpClient, type PromiseFsClient } from "isomorphic-git";
import http from "isomorphic-git/http/node";
import { profileRecord, type VaultProviderRequest } from "../shared/userProfile";

class VaultProviderError extends Error {}
const fail = (message: string): never => { throw new VaultProviderError(message); };
const cleanLabel = (text: string) => text.replace(/[\u0000-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069]/g, "�");
const note = (path: string) => /\.(md|markdown|txt)$/i.test(path) && path.split("/").every(p => p && !p.startsWith(".") && p !== "node_modules" && !/[\\:\u0000-\u001f]/.test(p));
const preview = (paths: string[]) => paths.slice(0, 16).map(cleanLabel).join("\n") + (paths.length > 16 ? "\n… and " + (paths.length - 16) + " more" : "");
export function readProviderRequest(input: unknown): VaultProviderRequest {
  const r = profileRecord(input, ["action", "message", "token"], "Vault provider");
  if (typeof r.action !== "string" || !["status","stage","commit","pull","push","obsidian"].includes(String(r.action))) fail("Choose a supported vault action.");
  if (r.message !== undefined && (r.action !== "commit" || typeof r.message !== "string" || !r.message.trim() || r.message.length > 500 || /[\r\n\0]/.test(r.message))) fail("Use a single-line commit message (1–500 characters).");
  if (r.token !== undefined && (!["pull","push"].includes(String(r.action)) || typeof r.token !== "string" || !/^[\x21-\x7e]{1,512}$/.test(r.token))) fail("Enter a valid temporary GitHub token.");
  return r as unknown as VaultProviderRequest;
}

function inside(root: string, path: string) {
  const rel = relative(root, path);
  return !isAbsolute(rel) && rel !== ".." && !rel.startsWith(".." + sep);
}
function remoteUrl(raw: unknown) {
  try {
    if (typeof raw === "string" && /^https:\/\//i.test(raw) && !/[\\\s\u0000-\u001f]/.test(raw)) {
      const u = new URL(raw);
      if (!u.username && !u.password && !u.search && !u.hash && u.pathname !== "/" && !/%(2e|2f|5c|0[0ad])/i.test(u.pathname))
        return u.href.replace(/\/$/, "");
    }
  } catch { /* Return no local path, credential or malformed URL. */ }
  return undefined;
}

/** Isomorphic-git doesn't execute hooks, external diff/clean filters, transport
 * helpers or shell commands. Refuse linked worktrees, symlinks and hard-linked
 * files rather than letting checkout, a ref, or .git indirection escape the picker. */
export function vaultGitFs(root: string, current: () => Promise<void>): PromiseFsClient {
  async function check(path: string) {
    if (typeof path !== "string" || !inside(root, resolve(path))) fail("Git access must stay inside the selected vault.");
    await current();
    const rel = relative(root, resolve(path)); let at = root;
    for (const part of ["", ...(rel ? rel.split(sep) : [])]) {
      at = part ? join(at, part) : at;
      const s = await disk.lstat(at).catch(e => { if ((e as NodeJS.ErrnoException).code === "ENOENT") return undefined; throw e; });
      if (!s) break;
      if (s.isSymbolicLink() || (!s.isDirectory() && (!s.isFile() || s.nlink !== 1))) fail("Git operations need a vault without filesystem links or special files.");
    }
  }
  const promises: Record<string, Function> = {};
  for (const k of ["readFile","writeFile","unlink","readdir","mkdir","rmdir","stat","lstat","chmod"] as const) {
    promises[k] = async (p: string, ...args: unknown[]) => {
      await check(p);
      return Reflect.apply(disk[k], disk, [p, ...args]);
    };
  }
  promises.symlink = promises.readlink = async () => fail("Git operations do not follow or create filesystem links.");
  return { promises } as PromiseFsClient;
}

export async function resolveObsidianCli(root: string) {
  const env = process.env;
  const bins = [...(env.PATH ?? "").split(delimiter), "/opt/homebrew/bin", "/usr/local/bin", join(homedir(),".local","bin"),
    ...(env.APPDATA ? [join(env.APPDATA,"npm")] : [])].filter(p => p && isAbsolute(p) && !inside(root,resolve(p)));
  for (const bin of new Set(bins)) {
    // POSIX npm links ob to cli.js; Windows has a shell shim, which we never execute.
    for (const candidate of [join(bin,"ob"), join(bin,"node_modules","obsidian-headless","cli.js")]) {
      try {
        const file = await disk.realpath(candidate);
        if (inside(root,file) || basename(file) !== "cli.js" || basename(dirname(file)) !== "obsidian-headless") continue;
        const meta = JSON.parse(await disk.readFile(join(dirname(file),"package.json"),"utf8"));
        if (meta.name === "obsidian-headless" && (meta.bin?.ob === "cli.js" || meta.bin?.ob === "./cli.js") && (await disk.stat(file)).isFile()) return file;
      } catch { /* Try another installed provider, never download a package. */ }
    }
  }
  return fail("Install the official obsidian-headless package and pair a dedicated vault copy first (see the setup instructions).");
}
async function officialSync(root: string) {
  const cli = await resolveObsidianCli(root);
  const env: NodeJS.ProcessEnv = { ELECTRON_RUN_AS_NODE: "1" };
  for (const key of ["HOME","USERPROFILE","APPDATA","LOCALAPPDATA","XDG_CONFIG_HOME","SystemRoot","SYSTEMROOT","TEMP","TMP","TMPDIR","LANG"])
    if (process.env[key]) env[key] = process.env[key];
  await new Promise<void>((ok,no) => {
    const child = spawn(process.execPath,[cli,"sync","--path",root],{cwd:dirname(cli),env,shell:false,windowsHide:true,stdio:"ignore",timeout:180_000});
    child.once("error", () => no(new VaultProviderError("Could not start Obsidian Headless. Check its installation.")));
    child.once("close", code => code === 0 ? ok() : no(new VaultProviderError("Obsidian Sync did not finish. Check your subscription, ob login and sync-setup for this folder. No success was recorded.")));
  });
}
type Options = { syncObsidian?(root:string):Promise<void>; httpClient?: HttpClient };
export async function runVaultProvider(root: string, raw: VaultProviderRequest, current: () => Promise<void>, confirm: (detail:string)=>Promise<boolean>, opts: Options = {}) {
  const req = readProviderRequest(raw), title = cleanLabel(basename(root));
  const approve = async (detail: string) => { await current(); const yes = await confirm(detail); await current(); return yes; };
  await current();
  try {
    if (req.action === "obsidian") {
      if (!await approve(`Sync “${title}” with its paired Obsidian cloud vault now?\n\nThe official client can upload, download or delete files across the entire vault. Back it up first. Do not use desktop Obsidian Sync and Headless Sync on the same device, or layer Git sync on this copy.`)) return "Cancelled.";
      await (opts.syncObsidian ?? officialSync)(root); return "Obsidian Sync finished.";
    }
    const gitdir = join(root,".git"), metadata = await disk.lstat(gitdir).catch(()=>undefined);
    if (!metadata?.isDirectory() || metadata.isSymbolicLink()) fail("Link the root of an existing Git checkout (.git directory). Linked worktrees and bare repositories are not supported.");
    const fs = vaultGitFs(root,current), base = {fs,dir:root,gitdir};
    const branch = await git.currentBranch({...base,fullname:false});
    if (!branch || !/^[A-Za-z0-9_][A-Za-z0-9_.\/-]*$/.test(branch) || branch.includes("..")) return fail("Switch to a named branch in your Git client first.");
    const cols = await git.statusMatrix(base);
    const dirty = cols.filter(([,h,w,s])=>h!==w || h!==s);
    const staged = dirty.filter(([,h,,s])=>h!==s).map(r=>r[0]);
    const toStage = dirty.filter(([p,,w,s])=>note(p) && w!==s).map(r=>r[0]);
    const getHead = () => git.resolveRef({...base,ref:"HEAD"}).catch(e => { if(e.code==="NotFoundError")return "";throw e;});
    const head = await getHead();
    const alias = "origin", readRemote = async () => {
      const push = req.action === "push" && await git.getConfig({...base,path:"remote.origin.pushurl"});
      return remoteUrl(push || await git.getConfig({...base,path:"remote.origin.url"}));
    };
    const remote = await readRemote();
    if (req.action === "status") return [`Branch: ${cleanLabel(branch)} (${head.slice(0,10)||"no commits yet"})`,
      `Origin: ${remote ? cleanLabel(remote) : "no supported HTTPS origin"}`,`Changed: ${dirty.length}; staged: ${staged.length}`,preview(dirty.map(r=>r[0]))].filter(Boolean).join("\n");
    if (req.action==="pull" && dirty.length) fail("Pull requires a clean working tree and index. Commit, stash or move changes using your Git client first.");
    const checkRef = async () => {
      await current();
      if (await git.currentBranch(base)!==branch || await getHead()!==head) fail("The branch changed. Review its status and try again.");
    };
    if (req.action==="stage") {
      if(!toStage.length)return "No changed visible Markdown or text notes to stage.";
      if(!await approve(`Stage these ${toStage.length} note changes (including any listed deletions) in “${title}”? Nothing will be sent.\n\n${preview(toStage)}`))return "Cancelled.";
      await checkRef();
      for (const p of toStage) {
        const entry = await fs.promises.lstat(join(root,p)).catch((e: NodeJS.ErrnoException)=>{if(e.code!=="ENOENT")throw e;return undefined;});
        if(entry) await git.add({...base,filepath:p}); else await git.remove({...base,filepath:p});
      }
      return `Staged ${toStage.length} note change(s). Nothing was pushed.`;
    }
    if (req.action==="commit") {
      if(!staged.length)return "Nothing is staged. Stage your note changes first.";
      if(staged.some(p=>!note(p)))fail("The index includes a non-note or hidden path. Review and commit it yourself or unstage it first.");
      const msg=req.message?.trim()||"Update vault notes";
      const indexHash=async()=>createHash("sha256").update(await fs.promises.readFile(join(gitdir,"index"))).digest("hex");
      const stamp=await indexHash();
      const author = {name:(await git.getConfig({...base,path:"user.name"}))||"Vault editor",email:(await git.getConfig({...base,path:"user.email"}))||"vault@localhost"};
      if(!await approve(`Create a local commit on ${branch} as ${cleanLabel(author.name)} <${cleanLabel(author.email)}>?\n\n${cleanLabel(msg)}\n\n${preview(staged)}\n\nNothing will be pushed.`))return "Cancelled.";
      await checkRef(); if(await indexHash()!==stamp)fail("The staged files changed. Review the index again.");
      const sha=await git.commit({...base,message:msg,author,disallowEmpty:true});return `Committed ${sha.slice(0,10)} locally. Nothing was pushed.`;
    }
    if(!remote) return fail("Set an HTTPS origin without embedded credentials in the selected Git repository first.");
    const url=new URL(remote);
    if(req.token && url.origin!=="https://github.com")fail("The optional token may be sent only to GitHub.com.");
    if(!head)fail("Create a local commit first.");
    const pulling=req.action==="pull";
    if(!await approve(`${pulling?"Fast-forward this clean checkout from":"Push the committed history of"} ${branch} ${pulling?"at":"to"} ${cleanLabel(remote)}?\n\n${pulling?"Tracked files may change or be deleted. Diverged branches are not merged.":"The whole committed branch history, not just notes, can become visible to the remote's audience. No force push."}`))return "Cancelled.";
    await checkRef(); if(await readRemote()!==remote) fail("The Git remote changed. Review it again.");
    const timeout=AbortSignal.timeout(120_000);
    const transport: HttpClient={request:async (input)=>{
      await current(); const dest=new URL(input.url);
      const allowed=[url.pathname.replace(/\/$/,"")];
      if(!url.pathname.endsWith(".git"))allowed.push(url.pathname+".git");
      if(dest.origin!==url.origin || dest.username || dest.password || !allowed.some(p=>["/info/refs","/git-upload-pack","/git-receive-pack"].includes(dest.pathname.slice(p.length)) && dest.pathname.startsWith(p+"/")))
        return fail("Git tried to contact a different destination. Check the configured origin.");
      return (opts.httpClient??http).request({...input,signal:timeout,fetchOptions:{followRedirects:false}});
    }};
    const network={...base,http:transport,url:remote,remote:alias,ref:branch,remoteRef:branch,corsProxy:"",
      ...(req.token?{onAuth:()=>({username:"x-access-token",password:req.token})}:{})};
    if(pulling) {
      const latest=await git.statusMatrix(base);if(latest.some(([,h,w,s])=>h!==w||h!==s))fail("The working tree is no longer clean.");
      const fetched=await git.fetch({...network,singleBranch:true,tags:false});
      const tip=fetched.fetchHead;if(!tip) return fail("The remote did not supply the requested branch.");
      if(tip===head || await git.isDescendent({...base,oid:head,ancestor:tip}))return `Already up to date on ${branch}.`;
      if(!await git.isDescendent({...base,oid:tip,ancestor:head}))fail("Branches diverged. Resolve this in your Git client; no changes were merged.");
      // Inspect the incoming tree before changing HEAD/index/notes. This client does
      // not materialize symlinks, submodules or non-portable path components.
      const trees=[tip],seen=new Set<string>();
      while(trees.length){
        const oid=trees.pop()!;if(seen.has(oid))continue;seen.add(oid);
        for(const e of (await git.readTree({...base,oid})).tree){
          if(!e.path || /[\\/:\u0000-\u001f]/.test(e.path) || /[. ]$/.test(e.path) || /^(?:\.git|git~[0-9]+)$/i.test(e.path) ||
              /^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(e.path))
            fail("The remote contains a non-portable Git path. The working tree was not updated.");
          if(e.type==="tree")trees.push(e.oid);
          else if(e.type!=="blob" || !["100644","100755"].includes(e.mode))
            fail("The remote contains a filesystem link or submodule. The working tree was not updated.");
        }
      }
      await checkRef();
      const checkout={...base,ref:tip,noUpdateHead:true};
      await git.checkout({...checkout,dryRun:true});await checkRef();
      await git.checkout(checkout);await checkRef();
      await git.merge({...base,ours:branch,theirs:tip,fastForwardOnly:true,author:{name:"Vault editor",email:"vault@localhost"}});
      return `Fast-forwarded ${branch} to ${tip.slice(0,10)}.`;
    }
    await git.push({...network,force:false,onPrePush:async info=>{await checkRef();return info.localRef.oid === head;}});return `Pushed ${head.slice(0,10)} to ${remote} (${branch}).`;
  } catch(error) {
    if(error instanceof VaultProviderError)throw error;
    const code=(error as {code?:string})?.code;
    if(["FastForwardError","MergeNotSupportedError","PushRejectedError","CheckoutConflictError"].includes(code??""))fail("Branches diverged, the remote rejected the update, or local changes conflict. Resolve this in your Git client; no force update was requested.");
    return fail("The vault operation did not complete. Check Git status, your HTTPS origin and permissions, or run the provider in your own client for details.");
  }
}
