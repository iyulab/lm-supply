using System.Diagnostics;
using System.Runtime.InteropServices;

namespace LMSupply.Llama.Server;

/// <summary>
/// The Visual C++ runtime a llama-server build for Windows needs and does not carry (<c>msvcp140.dll</c>,
/// <c>vcruntime140.dll</c>, <c>vcruntime140_1.dll</c>). Most machines have it; a new one may not, and Windows then ends the
/// program before its first line runs.
/// </summary>
internal static class WindowsRuntimeLibraries
{
    // STATUS_DLL_NOT_FOUND. No other platform has an exit code this large.
    private const int DllNotFound = unchecked((int)0xC0000135);

    /// <summary>Whether a process that exited with <paramref name="exitCode"/> was ended because a library it needs was not found.</summary>
    internal static bool IsMissing(int exitCode) => exitCode == DllNotFound;

    /// <summary>
    /// Lets the server find libraries the application ships in its own folder: that folder is searched last, after the
    /// server's folder and the system's. Does nothing on another platform.
    /// </summary>
    internal static void AddApplicationFolder(ProcessStartInfo startInfo) =>
        AddFolder(startInfo, AppContext.BaseDirectory);

    internal static void AddFolder(ProcessStartInfo startInfo, string folder)
    {
        if (!OperatingSystem.IsWindows() || string.IsNullOrEmpty(folder))
            return;

        startInfo.Environment.TryGetValue("PATH", out var path);
        startInfo.Environment["PATH"] = string.IsNullOrEmpty(path) ? folder : $"{path.TrimEnd(';')};{folder}";
    }

    /// <summary>What a person can do about it, for the message of the failure.</summary>
    internal static string Explanation(Architecture architecture) =>
        "Windows did not find a library llama-server needs. On a new installation this is usually the Microsoft Visual C++ " +
        $"2015-2022 Redistributable: install https://aka.ms/vs/17/release/vc_redist.{(architecture == Architecture.Arm64 ? "arm64" : "x64")}.exe, " +
        "or ship msvcp140.dll, vcruntime140.dll and vcruntime140_1.dll in the application's folder. If it is installed, a file " +
        "of the llama-server build was removed, for example by a virus scanner";
}
