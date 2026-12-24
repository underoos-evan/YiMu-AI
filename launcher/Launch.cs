using System;
using System.IO;
using System.IO.Compression;
using System.Diagnostics;
using System.Windows.Forms;
using System.Security.Principal;
using System.Threading;
using System.Text;
class Boot {
#if LITE
 static readonly bool Lite=true;
#else
 static readonly bool Lite=false;
#endif
 static string Home(){
  string parent=Path.GetDirectoryName(Application.ExecutablePath);
  if(Lite)return Path.Combine(parent,"译幕AI-轻量版");
  if(Directory.Exists(Path.Combine(parent,"运行数据")) || Path.GetFileName(parent)=="译幕AI")return parent;
  return Path.Combine(parent,"译幕AI");
 }
 static string Dir(){
  return Directory.CreateDirectory(Path.Combine(Home(),"运行数据",WindowsIdentity.GetCurrent().User.Value)).FullName;
 }
 // Invert the byte planes written in pack.py once, before the runtime sees the model.
 static void RestoreModel(ZipArchiveEntry e,string file,int stride){
  byte[] packed=new byte[4194304], raw=new byte[packed.Length];
  string stage=file+"."+Guid.NewGuid().ToString("N")+".tmp";
  try{
   using(var input=e.Open())
   using(var output=new FileStream(stage,FileMode.CreateNew,FileAccess.Write,FileShare.None,1048576)){
    long left=e.Length;
    while(left>0){
     int size=(int)Math.Min(packed.Length,left),offset=0;
     while(offset<size){
      int got=input.Read(packed,offset,size-offset);
      if(got==0)throw new InvalidDataException("模型文件不完整");
      offset+=got;
     }
     int pos=0;
     for(int plane=0;plane<stride;plane++)
      for(int j=plane;j<size;j+=stride)raw[j]=packed[pos++];
     output.Write(raw,0,size);
     left-=size;
    }
   }
   if(File.Exists(file))File.Replace(stage,file,null);
   else File.Move(stage,file);
  }finally{if(File.Exists(stage))File.Delete(stage);}
 }
 static string Local(string dir,string[] labels){
  string code=System.Globalization.CultureInfo.CurrentUICulture.Name.ToLowerInvariant();
  string path=Path.Combine(dir,"ui-language.txt");
  try{if(File.Exists(path)){string pref=File.ReadAllText(path).Trim();if(pref!="auto")code=pref.ToLowerInvariant();}}catch(IOException){}
  string key=code.Split('-')[0];
  int i=Array.IndexOf(new[]{"zh","zh-tw","en","ja","ko","de","fr","es","it"},key);
  if(key=="zh" && (code.Contains("hant")||code.EndsWith("-tw")||code.EndsWith("-hk")||code.EndsWith("-mo")))i=1;
  return labels[i<0?2:i];
 }
 static bool ReadyLarge(string largeDir){
  foreach(var name in new[]{"model.bin","config.json","preprocessor_config.json","tokenizer.json","vocabulary.json"})
    if(!File.Exists(Path.Combine(largeDir,name)))return false;
  return new FileInfo(Path.Combine(largeDir,"model.bin")).Length>2800000000L;
 }
 [STAThread] static void Main(string[] args){
  try{
   string dir=Dir(), exe=Application.ExecutablePath;
   string run=Path.Combine(dir,"YiMuAI.exe"),mark=Path.Combine(dir,".v263-portable-ready");
   string exeSig=new FileInfo(exe).Length+":"+new FileInfo(exe).LastWriteTimeUtc.Ticks;
   string largeDir=Path.Combine(Home(),"模型","翻译与扩展","large-v3");
   bool verify=args.Length==1&&args[0]=="--verify-package";
   using(Mutex m=new Mutex(false,@"Local\YiMuAI_26_"+WindowsIdentity.GetCurrent().User.Value)){
    try{if(!m.WaitOne(180000))throw new Exception("另一个窗口正在准备模型，请稍后重试。");}catch(AbandonedMutexException){}
    try{
     if((!Lite&&!ReadyLarge(largeDir))||!File.Exists(Path.Combine(dir,@"terms22.json"))||!File.Exists(Path.Combine(dir,@"fonts\HarmonyOS_Sans_SC_Regular.ttf"))||!File.Exists(Path.Combine(dir,@"runtime\llama-server.exe"))||!File.Exists(Path.Combine(Home(),@"模型\OCR\rec.onnx"))||!File.Exists(Path.Combine(Home(),@"模型\OCR\det.onnx"))||!File.Exists(Path.Combine(dir,"Kim_Vocal_2.onnx"))||!File.Exists(mark)||File.ReadAllText(mark).Trim()!=exeSig||!File.Exists(run)||!File.Exists(Path.Combine(Home(),@"模型\Whisper-Small\model.bin"))||!File.Exists(Path.Combine(dir,@"_internal\codex-rejected-cas.pem"))){
      Form box=null;ProgressBar bar=null;
      if(!verify){
       Application.EnableVisualStyles();box=new Form();box.Text="YiMu AI  ·  "+Local(dir,new[]{"首次启动正在准备本地模型","首次啟動正在準備本機模型","Preparing local models","ローカルモデルを準備しています","로컬 모델 준비 중","Lokale Modelle werden vorbereitet","Préparation des modèles locaux","Preparando modelos locales","Preparazione dei modelli locali"});box.Width=520;box.Height=96;box.ControlBox=false;box.StartPosition=FormStartPosition.CenterScreen;
       bar=new ProgressBar();bar.Dock=DockStyle.Fill;box.Controls.Add(bar);box.Show();Application.DoEvents();
      }
      using(var z=ZipFile.OpenRead(exe)){
       int i=0;
       foreach(var e in z.Entries){
        string target=dir,entry=e.FullName;
        if(entry.StartsWith("builtin-large/",StringComparison.Ordinal)){
         if(Lite)continue;
         target=largeDir;entry=entry.Substring("builtin-large/".Length);
        }else if(entry=="rec.onnx" || entry=="det.onnx"){
         target=Path.Combine(Home(),"模型","OCR");
        }else if(entry.StartsWith("models/",StringComparison.Ordinal)){
         target=Path.Combine(Home(),"模型","Whisper-Small");entry=entry.Substring(7);
        }
        string f=Path.GetFullPath(Path.Combine(target,entry));
        if(!f.StartsWith(target+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new Exception("文件路径无效");
        Directory.CreateDirectory(Path.GetDirectoryName(f));
        if(!(entry.EndsWith(".onnx",StringComparison.OrdinalIgnoreCase)||entry.EndsWith(".onnx.data",StringComparison.OrdinalIgnoreCase)||entry=="model.bin") || !File.Exists(f) || new FileInfo(f).Length!=e.Length){
         if(e.FullName=="models/model.bin" || e.FullName=="builtin-large/model.bin")RestoreModel(e,f,2);
         else if(e.FullName=="Kim_Vocal_2.onnx")RestoreModel(e,f,4);
         else e.ExtractToFile(f,true);
        }
        if(bar!=null){bar.Value=++i*100/Math.Max(1,z.Entries.Count);Application.DoEvents();}
       }
      }
      File.WriteAllText(mark,exeSig);
      if(box!=null)box.Close();
     }
    }finally{m.ReleaseMutex();}
   }
   string a="";foreach(string s in args)if(File.Exists(s))a+=" \""+Path.GetFullPath(s)+"\"";
   var pi=new ProcessStartInfo(run,verify?"--verify-package":a);pi.WorkingDirectory=dir;pi.UseShellExecute=false;
   string tmp=Directory.CreateDirectory(Path.Combine(dir,"cache")).FullName;
   pi.EnvironmentVariables["YIMU_EDITION"]=Lite?"lite":"full";
   pi.EnvironmentVariables["TEMP"]=tmp;pi.EnvironmentVariables["TMP"]=tmp;pi.EnvironmentVariables["YIMU_BASE"]=Home();
   pi.EnvironmentVariables["HF_HOME"]=tmp;pi.EnvironmentVariables["CUDA_CACHE_PATH"]=Path.Combine(tmp,"CUDA");
   pi.EnvironmentVariables["QT_SHADER_CACHE_PATH"]=Path.Combine(tmp,"QtShader");
   var process=Process.Start(pi);if(verify)process.WaitForExit();
  }catch(Exception e){MessageBox.Show(e.Message,"YiMu AI · "+Local(Dir(),new[]{"启动失败","啟動失敗","Startup failed","起動エラー","시작 실패","Startfehler","Échec du démarrage","Error de inicio","Avvio non riuscito"}));}
 }
}
