using AwesomeAssertions;
using LMSupply.Exceptions;
using LMSupply.Llama.Server;

namespace LMSupply.Llama.Tests.Server;

/// <summary>
/// A llama-server that fails to start is reported as an <see cref="InferenceBackendStartException"/> whose
/// <see cref="InferenceBackendStartException.Stage"/>, <see cref="InferenceBackendStartException.ExitCode"/> and
/// <see cref="InferenceBackendStartException.StartupLog"/> say what happened, so a host can tell "the binary never ran"
/// from "it ran and exited" without matching message text. Stand-in servers are small scripts that behave like a
/// failing llama-server.
/// </summary>
public sealed class LlamaServerStartFailureTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("lmsupply-start-failure-").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    [Fact]
    public async Task A_binary_that_does_not_exist_is_reported_as_not_launched()
    {
        var path = Path.Combine(_dir, OperatingSystem.IsWindows() ? "llama-server.exe" : "llama-server");

        var ex = await StartAsync(path);

        ex.Stage.Should().Be(InferenceBackendStartStage.NotLaunched);
        ex.ExitCode.Should().BeNull("a process that was never created has no exit code");
        ex.Message.Should().Contain(path, "the operator has to know which binary failed");
    }

    [Fact]
    public async Task A_server_that_exits_before_it_answers_health_carries_its_exit_code_and_output()
    {
        var path = StandIn("echo cannot open the model file >&2\nexit 3", "echo cannot open the model file 1>&2\r\nexit /b 3");

        var ex = await StartAsync(path);

        ex.Stage.Should().Be(InferenceBackendStartStage.ExitedBeforeReady);
        ex.ExitCode.Should().Be(3);
        ex.StartupLog.Should().Contain("cannot open the model file");
        ex.Message.Should().Contain("cannot open the model file", "the message still says why for a host that only logs it");
    }

    [Fact]
    public async Task A_server_that_rejects_its_command_line_is_reported_while_it_still_runs()
    {
        var path = StandIn(
            "echo 'error: invalid argument: --no-such-flag' >&2\nsleep 30",
            "echo error: invalid argument: --no-such-flag 1>&2\r\nping -n 31 127.0.0.1 >nul");

        var ex = await StartAsync(path);

        ex.Stage.Should().Be(InferenceBackendStartStage.RejectedCommandLine);
        ex.StartupLog.Should().Contain("invalid argument");
    }

    [Fact]
    public async Task A_server_that_rejects_its_command_line_and_exits_at_once_is_reported_as_rejected_with_its_exit_code()
    {
        // What llama-server itself does with an unknown argument: print the error and exit 1 before /health is up.
        var path = StandIn(
            "echo 'error: invalid argument: --no-such-flag' >&2\nexit 1",
            "echo error: invalid argument: --no-such-flag 1>&2\r\nexit /b 1");

        var ex = await StartAsync(path);

        ex.Stage.Should().Be(InferenceBackendStartStage.RejectedCommandLine);
        ex.ExitCode.Should().Be(1);
        ex.StartupLog.Should().Contain("invalid argument");
    }

    [Theory]
    [InlineData(-1058471934, true)]               // 0xC0E90002, STATUS_SYSTEM_INTEGRITY_POLICY_VIOLATION
    [InlineData(unchecked((int)0xC0000428), true)] // STATUS_INVALID_IMAGE_HASH
    [InlineData(unchecked((int)0xC0000362), true)] // STATUS_ACCESS_DISABLED_BY_POLICY_PATH
    [InlineData(unchecked((int)0xC0000005), false)] // access violation
    [InlineData(unchecked((int)0xC0000135), false)] // a DLL that is missing
    [InlineData(1, false)]
    [InlineData(0, false)]
    public void An_exit_code_says_whether_windows_refused_the_program(int exitCode, bool refused) =>
        WindowsExecutionPolicy.IsRefusal(exitCode).Should().Be(refused);

    [Theory]
    [InlineData(4551, InferenceBackendStartStage.RefusedByPolicy)] // ERROR_SYSTEM_INTEGRITY_POLICY_VIOLATION
    [InlineData(4581, InferenceBackendStartStage.RefusedByPolicy)] // ERROR_SYSTEM_INTEGRITY_REPUTATION_UNATTAINABLE
    [InlineData(1260, InferenceBackendStartStage.RefusedByPolicy)] // ERROR_ACCESS_DISABLED_BY_POLICY
    [InlineData(2, InferenceBackendStartStage.NotLaunched)]        // ERROR_FILE_NOT_FOUND
    [InlineData(5, InferenceBackendStartStage.NotLaunched)]        // ERROR_ACCESS_DENIED
    public void A_launch_windows_refused_is_told_apart_from_one_that_found_no_program(int error, InferenceBackendStartStage stage)
    {
        var failure = new InvalidOperationException("start", new System.ComponentModel.Win32Exception(error));

        var (actual, message) = LlamaServerProcess.LaunchFailure(failure, "the-path", LlamaServerBackend.Cpu, "dir");

        actual.Should().Be(stage);
        message.Should().Contain("the-path");
    }

    [Fact]
    public async Task A_server_windows_refused_after_it_was_created_is_reported_as_refused()
    {
        Assert.SkipUnless(OperatingSystem.IsWindows(), "only Windows keeps a 32-bit exit code");
        var path = StandIn("", "exit -1058471934");

        var ex = await StartAsync(path);

        ex.Stage.Should().Be(InferenceBackendStartStage.RefusedByPolicy);
        ex.ExitCode.Should().Be(-1058471934);
        ex.Message.Should().Contain("Smart App Control");
    }

    [Fact]
    public async Task A_server_that_misses_a_library_is_reported_as_missing_its_runtime()
    {
        Assert.SkipUnless(OperatingSystem.IsWindows(), "only Windows keeps a 32-bit exit code");
        var path = StandIn("", "exit -1073741515");

        var ex = await StartAsync(path);

        ex.Stage.Should().Be(InferenceBackendStartStage.MissingRuntime);
        ex.ExitCode.Should().Be(-1073741515);
        ex.Message.Should().Contain("Visual C++").And.Contain("vc_redist.");
    }

    [Theory]
    [InlineData(System.Runtime.InteropServices.Architecture.X64, "vc_redist.x64.exe")]
    [InlineData(System.Runtime.InteropServices.Architecture.Arm64, "vc_redist.arm64.exe")]
    public void The_missing_runtime_message_names_the_installer_of_the_machine(
        System.Runtime.InteropServices.Architecture architecture, string installer) =>
        WindowsRuntimeLibraries.Explanation(architecture).Should().Contain(installer);

    [Fact]
    public async Task A_server_searches_the_applications_folder_after_every_other()
    {
        Assert.SkipUnless(OperatingSystem.IsWindows(), "the search path of libraries is a Windows matter");
        var path = StandIn("", "echo %PATH% 1>&2\r\nexit /b 3");

        var ex = await StartAsync(path);

        ex.StartupLog.Trim().Should().EndWith(";" + AppContext.BaseDirectory);
    }

    [Fact]
    public async Task A_start_failure_is_a_model_load_failure_not_a_programming_error()
    {
        var path = StandIn("exit 1", "exit /b 1");

        var ex = await StartAsync(path);

        ex.Should().BeAssignableTo<ModelLoadException>();
        ex.Should().NotBeAssignableTo<InvalidOperationException>();
    }

    private async Task<InferenceBackendStartException> StartAsync(string serverPath)
    {
        var config = new LlamaServerConfig
        {
            ModelPath = Path.Combine(_dir, "model.gguf"),
            StartupTimeout = TimeSpan.FromSeconds(20),
            StartupStallTimeout = TimeSpan.FromSeconds(20),
        };

        var act = () => LlamaServerProcess.StartAsync(serverPath, config, LlamaServerBackend.Cpu, TestContext.Current.CancellationToken);

        return (await act.Should().ThrowAsync<InferenceBackendStartException>()).Which;
    }

    private string StandIn(string shBody, string cmdBody)
    {
        if (OperatingSystem.IsWindows())
        {
            var cmd = Path.Combine(_dir, "llama-server.cmd");
            File.WriteAllText(cmd, "@echo off\r\n" + cmdBody + "\r\n");
            return cmd;
        }

        var sh = Path.Combine(_dir, "llama-server");
        File.WriteAllText(sh, "#!/bin/sh\n" + shBody + "\n");
        File.SetUnixFileMode(sh, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        return sh;
    }
}
