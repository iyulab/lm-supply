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
