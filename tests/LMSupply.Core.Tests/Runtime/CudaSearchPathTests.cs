using AwesomeAssertions;
using LMSupply.Runtime;

namespace LMSupply.Core.Tests.Runtime;

public class CudaSearchPathTests
{
    private static readonly CuDnnInstallation ForCuda13 = new(@"C:\cudnn\9.28\bin\13.5\x64", new Version(9, 28), 13);
    private static readonly CuDnnInstallation ForCuda12 = new(@"C:\cudnn\9.28\bin\12.9\x64", new Version(9, 28), 12);

    [Fact]
    public void SearchPaths_HoldNoCuDnnBuiltForAnotherCudaMajor()
    {
        var paths = CudaEnvironment.SearchPathsFor(13, [], [ForCuda12, ForCuda13], _ => true);

        paths.Should().Equal(ForCuda13.LibraryPath);
    }

    [Fact]
    public void SearchPaths_AreEmptyWhenOnlyAnotherMajorsCuDnnIsInstalled()
    {
        CudaEnvironment.SearchPathsFor(13, [], [ForCuda12], _ => true).Should().BeEmpty();
    }

    [Fact]
    public void SearchPaths_PutTheNewestCuDnnFirst()
    {
        var older = new CuDnnInstallation(@"C:\cudnn\9.1\bin", new Version(9, 1), 13);

        CudaEnvironment.SearchPathsFor(13, [], [older, ForCuda13], _ => true).Should().Equal(ForCuda13.LibraryPath, older.LibraryPath);
    }

    [Fact]
    public void SearchPaths_KeepACuDnnWhoseCudaMajorIsNotKnown_AfterTheOnesBuiltForIt()
    {
        var unknown = new CuDnnInstallation(@"C:\cudnn\v9.28\bin", new Version(9, 28), 12, cudaMajorKnown: false);

        CudaEnvironment.SearchPathsFor(13, [], [unknown, ForCuda12, ForCuda13], _ => true)
            .Should().Equal(ForCuda13.LibraryPath, unknown.LibraryPath);
    }

    [Theory]
    [InlineData(@"C:\Program Files\NVIDIA\CUDNN\v9.28\bin\12.9\x64", 12)]
    [InlineData(@"C:\Program Files\NVIDIA\CUDNN\v9.28\bin\13.5\x64", 13)]
    [InlineData(@"C:\Program Files\NVIDIA\CUDNN\v9.28\bin\v12.9", 12)]
    [InlineData(@"C:\Program Files\NVIDIA\CUDNN\v9.28\bin\13", 13)]
    [InlineData(@"C:\tools\cudnn-windows-x86_64-9.14.0.64_cuda12-archive\bin", 12)]
    [InlineData("/opt/cudnn-linux-x86_64-9.14.0.64_cuda13-archive/lib", 13)]
    [InlineData(@"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin", 12)]
    [InlineData("/usr/local/cuda-13.0/lib64", 13)]
    [InlineData("/usr/local/cuda-12.6/./lib64", 12)]
    [InlineData("/usr/local/cuda-12.6/lib64/../lib64", 12)]
    [InlineData("/usr/local/cuda-12.6/lib64/stubs/..", 12)]
    [InlineData("/usr/local/cuda-12.6/lib64/stubs", null)]
    [InlineData("/usr/local/cuda-12/targets/x86_64-linux/lib", 12)]
    [InlineData(@"C:\tools\v12.6\bin", null)]
    [InlineData("/opt/cudaxx-12.6/lib", null)]
    // A folder named like a toolkit decides only when the library is in its own library folder
    [InlineData(@"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\extras\cudnn\cuda12\bin", null)]
    [InlineData("/srv/venvs/cuda-13/lib/python3.12/site-packages/nvidia/cudnn/lib", null)]
    [InlineData("/srv/cache/cuda-13/lib", 13)]
    [InlineData(@"D:\CUDA\v12.6\cudnn-for-13\bin", null)]
    [InlineData("/usr/lib/x86_64-linux-gnu/13", null)]
    [InlineData(@"C:\Program Files\NVIDIA\CUDNN\v9.8\bin", null)]
    [InlineData(@"C:\cudnn\9.28\bin", null)]
    [InlineData("/opt/cudnn/9.8.0.87/lib", null)]
    [InlineData("/srv/pyenv/versions/3.12.4/lib/python3.12/site-packages/nvidia/cudnn/lib", null)]
    [InlineData("/data/10/cudnn/lib", null)]
    [InlineData("/opt/app/1.0/cudnn/lib", null)]
    public void CudaMajor_IsReadOnlyFromTheLayoutsThatNameIt(string path, int? major)
    {
        CudaEnvironment.DetectCudaMajorFromCuDnnPath(path).Should().Be(major);
    }

    [Fact]
    public void Path_PutsTheGivenFirst_AlsoWhenItAlreadyHoldsThem()
    {
        // Entries without a drive letter: the separator is ':' off Windows
        var sep = Path.PathSeparator;
        var current = string.Join(sep, "/cudnn/9.28/bin/12.9/x64", "/windows", "/cudnn/9.28/bin/13.5/x64/");

        var path = RuntimeManager.PathWithFirst(current, ["/cudnn/9.28/bin/13.5/x64"]);

        path.Split(sep).Should().Equal("/cudnn/9.28/bin/13.5/x64", "/cudnn/9.28/bin/12.9/x64", "/windows");
    }

    [Fact]
    public void Path_TakesAQuotedCopyOfTheGivenOut_AndKeepsEmptyEntries()
    {
        var sep = Path.PathSeparator;
        var current = string.Join(sep, "\"/c\"", "/a", "", "/b");

        RuntimeManager.PathWithFirst(current, ["/c"]).Split(sep).Should().Equal("/c", "/a", "", "/b");
    }

    [Fact]
    public void Path_KeepsWhatItHeldWhenNothingIsGiven()
    {
        var current = string.Join(Path.PathSeparator, "/a", "/b");

        RuntimeManager.PathWithFirst(current, []).Should().Be(current);
    }

    // cuDNN copied into a CUDA toolkit is for that toolkit's CUDA, also when CUDNN_PATH names the toolkit and its folder says nothing
    [Theory]
    [InlineData("/x/cuda-12.6/lib", 12)]
    [InlineData("/x/cuda-12.6/lib/", 12)]
    [InlineData("/x/cuda-12.6", 12)]
    [InlineData("/X/CUDA-12.6/lib", 12)]
    [InlineData("/x/cuda-13.0/lib64", 13)]
    [InlineData("/x/cuda-12.60/lib", null)]
    [InlineData("/x/other/lib", null)]
    [InlineData("/x/cuda-12.6/./lib", 12)]
    [InlineData("/x/cuda-13.0/lib64/../lib64", 13)]
    [InlineData("/x/cuda-12.6/../other/lib", null)]
    // Further down than the installation's own library folder, a cuDNN can be for any CUDA
    [InlineData("/x/cuda-12.6/cudnn-for-13/lib", null)]
    [InlineData("/x/cuda-13.0/extras/cudnn/cuda12/lib", null)]
    [InlineData("/x/cuda-12.6/targets/x86_64-linux/lib", 12)]
    [InlineData(@"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin", 12)]
    [InlineData(@"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.6/bin/x64", 12)]
    public void A_cuDNN_folder_inside_a_CUDA_installation_is_for_its_major(string libPath, int? major)
    {
        var installations = new[]
        {
            new CudaInstallation("/x/cuda-12.6", new Version(12, 6)),
            new CudaInstallation("/x/cuda-13.0/", new Version(13, 0)),
            new CudaInstallation(@"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6", new Version(12, 6)),
        };

        CudaEnvironment.CudaMajorOfInstallationHolding(libPath, installations).Should().Be(major);
    }
}
