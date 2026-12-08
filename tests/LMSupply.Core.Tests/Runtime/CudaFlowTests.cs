using System.Reflection;
using AwesomeAssertions;
using LMSupply.Runtime;

namespace LMSupply.Core.Tests.Runtime;

[CollectionDefinition(nameof(CudaEnvironmentVariables), DisableParallelization = true)]
public sealed class CudaEnvironmentVariables;

// cuDNN copied into a CUDA 12 toolkit, with CUDNN_PATH naming that toolkit, on a host whose CUDA is 13: the CUDA 13 session must not
// search it, whether or not the toolkit is detected as a CUDA installation of its own
[Collection(nameof(CudaEnvironmentVariables))]
public sealed class CudaFlowTests
{
    private static readonly string[] Variables = ["CUDA_PATH", "CUDA_PATH_V12_6", "CUDA_PATH_V13_0", "CUDNN_PATH", "CUDNN_INSTALL_PATH", "CUDAToolkit_ROOT", "CUDA_HOME", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"];

    private static CudaEnvironment Fresh() => (CudaEnvironment)typeof(CudaEnvironment)
        .GetConstructor(BindingFlags.NonPublic | BindingFlags.Instance, Type.EmptyTypes)!.Invoke(null);

    // Detected (CUDA_PATH_V12_6) under a folder name that says nothing, or not detected under the name the toolkit installs as
    [Theory]
    [InlineData(true, "toolkit-a")]
    [InlineData(false, "cuda-12.6")]
    public void A_cuDNN_in_a_CUDA_12_toolkit_named_by_CUDNN_PATH_is_not_searched_for_CUDA_13(bool toolkitDetected, string folder)
    {
        var root = Path.Combine(Path.GetTempPath(), "lmsupply-cuda-" + Guid.NewGuid().ToString("N"));
        var cuda13 = Path.Combine(root, "cuda-13.0");
        var cuda12 = Path.Combine(root, folder);
        // Where detection looks for the library: bin on Windows, lib elsewhere
        foreach (var libraryFolder in new[] { "bin", "lib" })
        {
            Directory.CreateDirectory(Path.Combine(cuda13, libraryFolder));
            Directory.CreateDirectory(Path.Combine(cuda12, libraryFolder));
            File.WriteAllText(Path.Combine(cuda12, libraryFolder, CudaEnvironment.GetCuDnnLibraryName(9)), string.Empty);
        }

        var saved = Variables.ToDictionary(v => v, Environment.GetEnvironmentVariable);
        try
        {
            foreach (var variable in Variables)
            {
                Environment.SetEnvironmentVariable(variable, null);
            }

            Environment.SetEnvironmentVariable("CUDA_PATH", cuda13);
            Environment.SetEnvironmentVariable("CUDA_PATH_V12_6", toolkitDetected ? cuda12 : null);
            Environment.SetEnvironmentVariable("CUDNN_PATH", cuda12);
            var environment = Fresh();
            environment.Initialize();

            environment.GetDllSearchPaths(13).Should().NotContain(p => p.StartsWith(cuda12, StringComparison.OrdinalIgnoreCase));
            // A host's own cuDNN, found where detection looks by default, is not this test's
            environment.CuDnnInstallations.Where(c => c.LibraryPath.StartsWith(root, StringComparison.OrdinalIgnoreCase)).Should().ContainSingle().Which.Should().Match<CuDnnInstallation>(c => c.CudaMajorVersion == 12 && c.CudaMajorKnown);
        }
        finally
        {
            foreach (var (variable, value) in saved)
            {
                Environment.SetEnvironmentVariable(variable, value);
            }

            Directory.Delete(root, recursive: true);
        }
    }
}
