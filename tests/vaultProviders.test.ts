import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { mkdtemp, writeFile, readFile, rm, symlink, mkdir } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { execFileSync } from "node:child_process";
import { runVaultProvider, readProviderRequest } from "../src/main/vaultProviders";
import { IPC } from "../src/shared/ipc";
import { REMOTE_HOST_RPC_CHANNELS } from "../src/main/remoteHostGateway";

describe("desktop-only vault transports", () => {
  let dir: string;
  const guard = async () => {};
  const confirm = vi.fn(async (_detail: string) => true);
  const git = (...args: string[]) => execFileSync("git", args, { cwd: dir, encoding: "utf8" }).trim();
  beforeEach(async () => {
    confirm.mockReset().mockResolvedValue(true);
    dir = await mkdtemp(join(tmpdir(), "vault-providers-")); git("init", "-q", "-b", "main");
    git("config","user.name","Vault test");git("config","user.email","test@example.invalid");
    await writeFile(join(dir, "One.md"), "initial\n"); git("add","One.md"); git("commit","-qm","initial");
  });
  afterEach(async () => { await rm(dir,{recursive:true,force:true}); });
  it("does not expose the provider over hosted RPC or accept renderer paths or commands", () => {
    expect(REMOTE_HOST_RPC_CHANNELS.has(IPC.vaultProvider.run)).toBe(false);
    for (const r of [{action:"exec"},{action:"status",path:"/tmp"},{action:"pull",token:"a\nb"}])
      expect(() => readProviderRequest(r)).toThrow();
  });
  it("syncs only the paired folder, on explicit approval, without touching brain access", async () => {
    const syncObsidian=vi.fn(async (_root:string)=>{});
    confirm.mockResolvedValueOnce(false);
    await expect(runVaultProvider(dir,{action:"obsidian"},guard,confirm,{syncObsidian})).resolves.toMatch(/cancel/i);
    expect(syncObsidian).not.toHaveBeenCalled();
    await expect(runVaultProvider(dir,{action:"obsidian"},guard,confirm,{syncObsidian})).resolves.toMatch(/finished/i);
    expect(syncObsidian).toHaveBeenCalledWith(dir);
  });
  it("versions changed notes without sweeping unrelated files into the commit", async () => {
    await writeFile(join(dir,"One.md"),"second\n"); await writeFile(join(dir,"private.bin"),"keep local");
    await writeFile(join(dir,"Two.md"),"another note"); await mkdir(join(dir,".obsidian"));await writeFile(join(dir,".obsidian","private.md"),"settings");
    const status=await runVaultProvider(dir,{action:"status"},guard,confirm); expect(status).toContain("main");expect(status).toContain("One.md");expect(confirm).not.toHaveBeenCalled();
    await runVaultProvider(dir,{action:"stage"},guard,confirm);
    expect(git("diff","--cached","--name-only")).toBe("One.md\nTwo.md");
    await runVaultProvider(dir,{action:"commit",message:"Journal update"},guard,confirm);
    expect(git("log","-1","--format=%s")).toBe("Journal update");expect(git("show","HEAD:One.md")).toBe("second");
    expect(await readFile(join(dir,"private.bin"),"utf8")).toBe("keep local");
    git("add","private.bin");await expect(runVaultProvider(dir,{action:"commit",message:"notes"},guard,confirm)).rejects.toThrow(/non-note/);
  });
  it("refuses dirty pulls, non-HTTPS remotes, and credentials to non-GitHub Git servers",async()=>{
    git("remote","add","origin","https://github.com/example/notes.git");
    await writeFile(join(dir,"One.md"),"unstaged");
    await expect(runVaultProvider(dir,{action:"pull"},guard,confirm)).rejects.toThrow(/clean/);
    git("remote","set-url","origin","file:///tmp/other");
    await expect(runVaultProvider(dir,{action:"push"},guard,confirm)).rejects.toThrow(/HTTPS/);
    git("remote","set-url","origin","https://example.org/notes.git");
    await expect(runVaultProvider(dir,{action:"push",token:"sensitive"},guard,confirm)).rejects.toThrow(/GitHub/);
    expect(confirm).not.toHaveBeenCalled();
  });
  it("cancels before contacting the remote; never exposes embedded URL credentials",async()=>{
    git("remote","add","origin","https://github.com/example/notes.git");confirm.mockResolvedValueOnce(false);
    await expect(runVaultProvider(dir,{action:"push"},guard,confirm)).resolves.toMatch(/cancel/i);
    expect(confirm).toHaveBeenCalledWith(expect.stringContaining("github.com/example/notes.git"));
    git("remote","set-url","origin","https://user:SECRET@github.com/example/notes.git");
    expect(await runVaultProvider(dir,{action:"status"},guard,confirm)).not.toContain("SECRET");
    await expect(runVaultProvider(dir,{action:"push"},guard,confirm)).rejects.toThrow(/HTTPS/);
  });
  it.runIf(process.platform!=="win32")("rejects filesystem aliases outside the selected root",async()=>{
    await symlink(join(dir,".."),join(dir,"other"));
    await expect(runVaultProvider(dir,{action:"stage"},guard,confirm)).rejects.toThrow(/link/);
  });
  it("round-trips real commits with a private disposable Git HTTP backend, without contacting GitHub",async()=>{
    const work=await mkdtemp(join(tmpdir(),"vault-http-")), remote=join(work,"notes.git"),peer=join(work,"peer");
    try {
      const command=(cwd:string,...args:string[])=>execFileSync("git",args,{cwd,encoding:"utf8",stdio:["ignore","pipe","pipe"]}).trim();
      command(work,"init","--bare","-b","main",remote);command(remote,"config","http.receivepack","true");
      command(dir,"push",remote,"HEAD:main");command(work,"clone",remote,peer);
      git("remote","add","origin","https://github.com/example/notes.git");
      const seen:string[]=[];
      const localHttp:import("isomorphic-git").HttpClient={request:async r=>{
        const u=new URL(r.url);seen.push(u.host+u.pathname);
        expect(u.host).toBe("github.com");expect(u.pathname.startsWith("/example/notes.git/")).toBe(true);
        expect(r.fetchOptions.followRedirects).toBe(false);
        if(!Object.entries(r.headers??{}).some(([k,v])=>k.toLowerCase()==="authorization"&&v.startsWith("Basic "))){
          return {url:r.url,method:r.method,statusCode:401,statusMessage:"Unauthorized",headers:{"www-authenticate":'Basic realm="fixture"'},body:(async function*(){yield Buffer.alloc(0);})()};
        }
        const chunks:Uint8Array[]=[]; if(r.body)for await (const c of r.body)chunks.push(c);
        const payload=Buffer.concat(chunks);
        const raw=execFileSync("git",["http-backend"],{cwd:work,input:payload, env:{...process.env,GIT_PROJECT_ROOT:work,GIT_HTTP_EXPORT_ALL:"1",
          REMOTE_USER:"fixture",REQUEST_METHOD:r.method??"GET",QUERY_STRING:u.search.slice(1),PATH_INFO:u.pathname.replace(/^\/example/,""),
          CONTENT_TYPE:Object.entries(r.headers??{}).find(([k])=>k.toLowerCase()==="content-type")?.[1]??"",CONTENT_LENGTH:String(payload.length)}});
        const end=raw.indexOf("\r\n\r\n"), headers=Object.fromEntries(raw.subarray(0,end).toString().split("\r\n").map(line=>{const n=line.indexOf(":");return [line.slice(0,n).toLowerCase(),line.slice(n+1).trim()]}));
        return {url:r.url,method:r.method,statusMessage:"fixture",statusCode:headers.status?Number(headers.status.slice(0,3)):200,headers,body:(async function*(){yield raw.subarray(end+4);})()};
      }};
      await writeFile(join(dir,"One.md"),"pushed\n");git("commit","-qam","from app");
      await expect(runVaultProvider(dir,{action:"push",token:"disposable-fixture"},guard,confirm,{httpClient:localHttp})).resolves.toMatch(/pushed/i);
      expect(command(remote,"show","main:One.md")).toBe("pushed");
      command(peer,"pull","--ff-only");await writeFile(join(peer,"Two.md"),"peer update\n");command(peer,"add","Two.md");
      command(peer,"-c","user.name=Peer","-c","user.email=peer@example.invalid","commit","-qm","peer update");command(peer,"push");
      await expect(runVaultProvider(dir,{action:"pull",token:"disposable-fixture"},guard,confirm,{httpClient:localHttp})).resolves.toMatch(/fast-forward/i);
      expect(await readFile(join(dir,"Two.md"),"utf8")).toBe("peer update\n");
      const before=git("rev-parse","HEAD");const blob=command(peer,"rev-parse","HEAD:Two.md");
      command(peer,"update-index","--add","--cacheinfo",`120000,${blob},Not-a-note-link`);
      command(peer,"-c","user.name=Peer","-c","user.email=peer@example.invalid","commit","-qm","Unsupported link");command(peer,"push");
      await expect(runVaultProvider(dir,{action:"pull",token:"disposable-fixture"},guard,confirm,{httpClient:localHttp})).rejects.toThrow(/filesystem link/);
      expect(git("rev-parse","HEAD")).toBe(before);expect(git("status","--porcelain")).toBe("");
      expect(seen.some(s=>s.endsWith("git-receive-pack"))).toBe(true);expect(seen.some(s=>s.endsWith("git-upload-pack"))).toBe(true);
    } finally {await rm(work,{recursive:true,force:true});}
  });
});
