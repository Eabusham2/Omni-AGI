import { useState } from "react";
import type { VaultProviderRequest, UserProfileApi } from "../../shared/userProfile";

/** Human-operated settings only; remote/mobile sessions never receive the bridge. */
export function VaultProviderControls({run,disabled}:{run: NonNullable<UserProfileApi["runVaultProvider"]>;disabled:boolean}) {
  const [busy,setBusy]=useState(false),[result,setResult]=useState(""),[token,setToken]=useState(""),[message,setMessage]=useState("");
  const [provider,setProvider]=useState<"obsidian"|"git">("obsidian");
  const act=async (action:VaultProviderRequest["action"])=>{
    if(busy||disabled)return;setBusy(true);setResult("");
    const secret=token.trim();setToken("");
    try {setResult(await run({action,...(action==="commit"&&message.trim()?{message:message.trim()}:{}),
      ...((action==="pull"||action==="push")&&secret?{token:secret}:{})}));}
    catch(error){setResult(error instanceof Error?error.message:"The provider did not complete.");}
    finally{setBusy(false);}
  };
  return <details className="onboarding-profile__notice"><summary>Cloud sync and Git / GitHub</summary>
    <fieldset disabled={disabled||busy}><legend>Sync this linked folder</legend>
      <label>Provider <select value={provider} onChange={e=>{setProvider(e.currentTarget.value as typeof provider);setResult("");setToken("");}}>
        <option value="obsidian">Obsidian Sync</option><option value="git">Git / GitHub</option></select></label>
      {provider==="obsidian"?<>
        <p>Use a dedicated local copy paired with the official Obsidian Headless client. Back up first. A Sync subscription is required. Do not use desktop Obsidian Sync and Headless Sync on the same device. If desktop Sync is already running here, just link its local folder and let Obsidian sync it. Never layer multiple sync clients on one copy.</p>
        <p>One-time setup with Node 22+ in your terminal, using your own vault name and folder:</p>
        <pre>{'npm install -g obsidian-headless\nob login\nob sync-setup --vault "Vault name" --path "/path/to/copy"'}</pre>
        <button type="button" className="button button--ghost" onClick={()=>void act("obsidian")}>Sync with Obsidian now</button>
      </>:<>
        <p>Link the root of a Git checkout. For GitHub, use a clean HTTPS origin and an optional fine-grained token scoped to that repository. The token is not saved. For remote issues and pull requests, use the GitHub or GitHub read-only integration in the MCP catalog.</p>
        <label>Commit message <input value={message} maxLength={500} placeholder="Update vault notes" onChange={e=>setMessage(e.currentTarget.value)}/></label>
        <label>Optional GitHub token <input type="password" autoComplete="off" spellCheck={false} value={token} onChange={e=>setToken(e.currentTarget.value)}/></label>
        <div className="onboarding-profile__actions">{([["status","Git status"],["stage","Stage note changes"],["commit","Commit staged notes"],["pull","Pull (fast-forward)"],["push","Push commits"]] as const).map(([id,label])=>
          <button type="button" key={id} className="button button--ghost" onClick={()=>void act(id)}>{label}</button>)}</div>
      </>}
    </fieldset>
    {busy&&<p role="status">Waiting for confirmation or provider…</p>}
    {result&&<pre role="status" style={{whiteSpace:"pre-wrap",overflowWrap:"anywhere"}}>{result}</pre>}
    <p>These controls move files. Auto-sync above controls learning from local note changes, not network transfers.</p>
  </details>;
}
