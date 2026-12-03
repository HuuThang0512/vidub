using System;
using System.Diagnostics;
using System.IO;
[assembly: System.Reflection.AssemblyTitle("ViDub")]
[assembly: System.Reflection.AssemblyProduct("ViDub")]
class L {
    [STAThread]
    static void Main() {
        string d = AppDomain.CurrentDomain.BaseDirectory;
        var p = new ProcessStartInfo("wscript.exe", "\"" + Path.Combine(d, "ViDub.vbs") + "\"");
        p.WorkingDirectory = d; p.UseShellExecute = false; p.CreateNoWindow = true;
        Process.Start(p);
    }
}
