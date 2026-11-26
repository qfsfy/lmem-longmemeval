using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Windows.Forms;

internal static class Launcher
{
    private static string QuoteArgument(string argument)
    {
        // Preserve backslashes before a quote and before the closing quote.
        return "\"" + Regex.Replace(argument, @"(\\*)""|(\\+)$", match =>
            match.Groups[1].Success
                ? new string('\\', 2 * match.Groups[1].Length + 1) + "\""
                : match.Value + match.Value) + "\"";
    }

    [STAThread]
    private static int Main(string[] args)
    {
        try
        {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            var start = new ProcessStartInfo
            {
                FileName = Path.Combine(root, "runtime", "python.exe"),
                Arguments = "-X utf8 -B -m lmem.desktop " + string.Join(" ", args.Select(QuoteArgument)),
                WorkingDirectory = root,
                CreateNoWindow = true,
                UseShellExecute = false
            };
            using (Process desktop = Process.Start(start))
            {
                desktop.WaitForExit();
                if (desktop.ExitCode == 0) return 0;
                throw new InvalidOperationException("Desktop exited with code " + desktop.ExitCode + ".");
            }
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message + "\nFor diagnostics, run lmem-cli.cmd from this folder.",
                            "LMem", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
