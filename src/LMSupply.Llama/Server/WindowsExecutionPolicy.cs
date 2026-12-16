using System.ComponentModel;

namespace LMSupply.Llama.Server;

/// <summary>
/// Recognizes the codes Windows ends a start with when its code-integrity or software-restriction policy (Smart App Control,
/// App Control for Business, AppLocker) does not let a program, or a library it loads, run. No other platform uses these
/// values: an exit code there is at most 255, and no errno is this large.
/// </summary>
internal static class WindowsExecutionPolicy
{
    // NTSTATUS facility "system integrity" with severity error: 0xC0E90001 and up. 0xC0E90002 is a policy violation.
    private const uint SystemIntegrityFacility = 0xC0E90000;

    /// <summary>Whether a process that exited with <paramref name="exitCode"/> was refused: its exit code is then an NTSTATUS.</summary>
    internal static bool IsRefusal(int exitCode)
    {
        var status = unchecked((uint)exitCode);
        return (status & 0xFFFF0000) == SystemIntegrityFacility
            || status is 0xC0000428                       // STATUS_INVALID_IMAGE_HASH
                or (>= 0xC0000361 and <= 0xC0000364);     // STATUS_ACCESS_DISABLED_BY_POLICY_*
    }

    /// <summary>Whether a launch failed because creating the process was refused.</summary>
    internal static bool IsRefusal(Exception? launchFailure)
    {
        for (var e = launchFailure; e is not null; e = e.InnerException)
        {
            if (e is Win32Exception { NativeErrorCode:
                    577                         // ERROR_INVALID_IMAGE_HASH
                    or 1260                     // ERROR_ACCESS_DISABLED_BY_POLICY
                    or (>= 4550 and <= 4559)    // ERROR_SYSTEM_INTEGRITY_*
                    or (>= 4580 and <= 4583) })
                return true;
        }
        return false;
    }

    /// <summary>What a person can do about it, for the message of the failure.</summary>
    internal const string Explanation =
        "Windows refused to run llama-server or a library it loads (Smart App Control or another application-control policy). " +
        "The llama-server builds that are downloaded are not code-signed. A second attempt can succeed when the refusal came from a reputation check; " +
        "otherwise the policy has to allow the files, or LlamaServerUpdateOptions.ServerBinaryPath has to name a signed build.";
}
