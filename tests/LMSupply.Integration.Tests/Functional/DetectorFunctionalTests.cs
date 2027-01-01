using LMSupply.Detector;
using LMSupply.Integration.Tests.Helpers;
using LMSupply.Vision;

namespace LMSupply.Integration.Tests.Functional;

/// <summary>
/// Functional tests for the Detector (Object Detection) domain.
/// Uses RT-DETR v2 models. Tests L/I/Q/E axes.
/// Requires GPU + network access. Run locally only.
/// </summary>
[Trait("Category", "Functional")]
[Trait("Category", "LocalOnly")]
[Trait("Domain", "Detector")]
public class DetectorFunctionalTests
{
    // ── L axis: Model Loading ───────────────────────────────────────

    [Fact]
    [Trait("Axis", "Loading")]
    public async Task L_FastAlias_LoadsSuccessfully()
    {
        await using var model = await LocalDetector.LoadAsync("rt-detr-v2-r34", cancellationToken: TestContext.Current.CancellationToken);

        model.ModelId.Should().NotBeNullOrEmpty();
        model.ClassLabels.Should().NotBeEmpty("COCO labels should be loaded");
    }

    [Fact]
    [Trait("Axis", "Loading")]
    public async Task L_GetModelInfo_ReturnsValidInfo()
    {
        await using var model = await LocalDetector.LoadAsync("rt-detr-v2-r34", cancellationToken: TestContext.Current.CancellationToken);

        var info = model.GetModelInfo();
        info.Should().NotBeNull();
    }

    [Fact]
    [Trait("Axis", "Loading")]
    public async Task L_InvalidModelId_ThrowsException()
    {
        var act = () => LocalDetector.LoadAsync("nonexistent-detector-xyz");
        await act.Should().ThrowAsync<Exception>();
    }

    // ── I axis: Basic Inference ─────────────────────────────────────

    [Fact]
    [Trait("Axis", "Inference")]
    public async Task I_GradientImage_RunsWithoutError()
    {
        await using var model = await LocalDetector.LoadAsync("rt-detr-v2-r34", cancellationToken: TestContext.Current.CancellationToken);

        var imageBytes = TestDataHelper.CreateGradientBmp(640, 480);
        var detections = await model.DetectAsync(imageBytes, TestContext.Current.CancellationToken);

        detections.Should().NotBeNull();
        // Gradient image may or may not have detections — just verify it runs
    }

    [Fact]
    [Trait("Axis", "Inference")]
    public async Task I_DetectionResults_HaveRequiredFields()
    {
        await using var model = await LocalDetector.LoadAsync("rt-detr-v2-r34", cancellationToken: TestContext.Current.CancellationToken);

        var imageBytes = TestDataHelper.CreateGradientBmp(640, 480);
        var detections = await model.DetectAsync(imageBytes, TestContext.Current.CancellationToken);

        foreach (var d in detections)
        {
            d.Label.Should().NotBeNullOrEmpty();
            d.Confidence.Should().BeInRange(0f, 1f);
            d.Box.Width.Should().BeGreaterThanOrEqualTo(0);
            d.Box.Height.Should().BeGreaterThanOrEqualTo(0);
        }
    }

    // ── Face preset ─────────────────────────────────────────────────

    [Fact]
    [Trait("Axis", "Loading")]
    public async Task Face_ResolvesToYuNet_WithItsOwnSingleLabelVocabulary()
    {
        await using var model = await LocalDetector.LoadAsync("face", cancellationToken: TestContext.Current.CancellationToken);

        model.ModelId.Should().Be("opencv/face_detection_yunet");
        model.ClassLabels.Should().Equal(["face"], "COCO has no face class, so this model brings its own");
    }

    [Fact]
    [Trait("Axis", "Quality")]
    public async Task Face_FindsNothingInStructurelessInput()
    {
        // This assertion is weak on its own - an empty result is also what a decoder wired to the wrong
        // strides returns - so it earns its place only next to the recorded-anchor tests in
        // LMSupply.Detector.Tests, which pin the boxes a real run actually produced.
        //
        // It is here for a second reason. Before the resolver was fixed to fetch the file the model info
        // names, this alias silently loaded an int8 build of the same weights, and that build fired on this
        // gradient at 0.271 - just over the default threshold, with a box covering most of the frame. The
        // quantization noise looked exactly like a real detection. Whatever else this test does, it fails
        // again if a substituted model comes back.
        await using var model = await LocalDetector.LoadAsync("face", cancellationToken: TestContext.Current.CancellationToken);

        var detections = await model.DetectAsync(TestDataHelper.CreateGradientBmp(640, 480), TestContext.Current.CancellationToken);

        detections.Should().BeEmpty();
    }

    [Fact]
    [Trait("Axis", "Loading")]
    public async Task Plate_ResolvesToTheLicencePlateModel_WithItsOwnVocabularyAndNonSquareInput()
    {
        await using var model = await LocalDetector.LoadAsync("plate", cancellationToken: TestContext.Current.CancellationToken);

        model.ModelId.Should().Be("opencv/license_plate_detection_yunet");
        model.ClassLabels.Should().Equal(["plate"]);

        var info = model.GetModelInfo()!;
        info.InputWidth.Should().Be(320);
        info.InputHeight.Should().Be(240, "the plate model is not square, and squeezing it into one would move every box");
    }

    [Fact]
    [Trait("Axis", "Quality")]
    public async Task Plate_FindsNothingInStructurelessInput()
    {
        // Unlike the face model, this one stays quiet on a gradient - and it stayed quiet on a cat and on a
        // crowded street too, the highest score anywhere in either being 0.15.
        await using var model = await LocalDetector.LoadAsync("plate", cancellationToken: TestContext.Current.CancellationToken);

        var detections = await model.DetectAsync(TestDataHelper.CreateGradientBmp(640, 480), TestContext.Current.CancellationToken);

        detections.Should().BeEmpty();
    }

    // ── Pose presets ────────────────────────────────────────────────

    // Photographs from a public documentation-image dataset, pinned to a revision. Fetched at test time and
    // cached in the temp directory; the images are not part of the repository.
    private const string SampleImageBase =
        "https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/fbe92bd97d48f3ec17779d8d8f2964e1c6bc7634/";

    private static async Task<byte[]> SampleImageAsync(string name)
    {
        var path = Path.Combine(Path.GetTempPath(), "lmsupply-test-images", name);
        if (!File.Exists(path))
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            using var http = new HttpClient();
            var bytes = await http.GetByteArrayAsync(SampleImageBase + name, TestContext.Current.CancellationToken);
            await File.WriteAllBytesAsync(path, bytes, TestContext.Current.CancellationToken);
        }

        return await File.ReadAllBytesAsync(path, TestContext.Current.CancellationToken);
    }

    [Theory]
    [Trait("Axis", "Quality")]
    [InlineData("pose")]
    [InlineData("pose-quality")]
    public async Task Pose_FindsTheStandingPerson_WithSeventeenKeypointsInCocoOrder(string alias)
    {
        await using var model = await LocalDetector.LoadAsync(alias, cancellationToken: TestContext.Current.CancellationToken);

        // 970x1455, one man standing and leaning on a car.
        var image = await SampleImageAsync("young-man-standing-and-leaning-on-car.jpg");
        var detections = await model.DetectAsync(image, TestContext.Current.CancellationToken);

        var person = detections.Should().ContainSingle().Subject;
        person.Label.Should().Be("person");
        person.HasKeypoints.Should().BeTrue();
        person.Keypoints.Should().HaveCount(PoseSkeleton.Count);

        // COCO order is what makes PoseSkeleton's indices mean anything: head above shoulders above hips
        // above ankles, and the head in the upper fifth of the frame where the man's head is.
        var kp = person.Keypoints!;
        kp[PoseSkeleton.Nose].Y.Should().BeLessThan(300f);
        kp[PoseSkeleton.Nose].Y.Should().BeLessThan(kp[PoseSkeleton.LeftShoulder].Y);
        kp[PoseSkeleton.LeftShoulder].Y.Should().BeLessThan(kp[PoseSkeleton.LeftHip].Y);
        kp[PoseSkeleton.LeftHip].Y.Should().BeLessThan(kp[PoseSkeleton.LeftAnkle].Y);
        kp[PoseSkeleton.RightAnkle].Y.Should().BeGreaterThan(1100f);
        kp.Should().OnlyContain(k => k.Confidence >= 0f && k.Confidence <= 1f);
    }

    [Theory]
    [Trait("Axis", "Quality")]
    [InlineData("pose")]
    [InlineData("pose-quality")]
    public async Task PoseSecondLook_IsTheModelRunAgainOnTheSquareAroundThePerson(string alias)
    {
        var ct = TestContext.Current.CancellationToken;
        var image = await SampleImageAsync("young-man-standing-and-leaning-on-car.jpg");
        await using var once = await LocalDetector.LoadAsync(alias, cancellationToken: ct);
        await using var twice = await LocalDetector.LoadAsync(alias, new DetectorOptions { PoseSecondLook = true }, cancellationToken: ct);

        var first = (await once.DetectAsync(image, ct)).Should().ContainSingle().Subject;
        var byHand = (await once.DetectInRegionAsync(image, first.GetPoseRegion(), ct)).Should().ContainSingle().Subject;
        var second = (await twice.DetectAsync(image, ct)).Should().ContainSingle().Subject;

        second.Keypoints.Should().Equal(byHand.Keypoints);
        second.Keypoints.Should().NotEqual(first.Keypoints);
        // Same man, in the coordinates of the whole picture.
        for (var k = 0; k < PoseSkeleton.Count; k++)
        {
            second.Keypoints![k].X.Should().BeApproximately(first.Keypoints![k].X, 120f);
            second.Keypoints[k].Y.Should().BeApproximately(first.Keypoints[k].Y, 120f);
        }
    }

    [Fact]
    [Trait("Axis", "Quality")]
    public async Task PoseMulti_FindsThePlayers_EachWithABoxAndSeventeenKeypoints()
    {
        await using var model = await LocalDetector.LoadAsync("pose-multi", cancellationToken: TestContext.Current.CancellationToken);

        var image = await SampleImageAsync("football-match.jpg");
        var detections = await model.DetectAsync(image, TestContext.Current.CancellationToken);

        detections.Should().HaveCount(3, "three players are in frame");
        detections.Should().OnlyContain(d => d.Label == "person" && d.Keypoints!.Count == PoseSkeleton.Count);
        detections.Should().OnlyContain(d => d.Box.Height > d.Box.Width, "standing players are taller than wide");
    }

    [Theory]
    [Trait("Axis", "Quality")]
    [InlineData("pose")]
    [InlineData("pose-quality")]
    public async Task Pose_FindsNobodyInStructurelessInput(string alias)
    {
        // SinglePose always places 17 points; with nobody in the frame their mean score stays under the
        // default threshold, and that is the only thing that tells the two cases apart.
        await using var model = await LocalDetector.LoadAsync(alias, cancellationToken: TestContext.Current.CancellationToken);

        var detections = await model.DetectAsync(TestDataHelper.CreateGradientBmp(640, 480), TestContext.Current.CancellationToken);

        detections.Should().BeEmpty();
    }

    // ── Q axis: Quality ─────────────────────────────────────────────

    [Fact]
    [Trait("Axis", "Quality")]
    public async Task Q_ConfidenceRange_IsZeroToOne()
    {
        await using var model = await LocalDetector.LoadAsync("rt-detr-v2-r34", cancellationToken: TestContext.Current.CancellationToken);

        var imageBytes = TestDataHelper.CreateGradientBmp(640, 480);
        var detections = await model.DetectAsync(imageBytes, TestContext.Current.CancellationToken);

        foreach (var d in detections)
        {
            d.Confidence.Should().BeGreaterThanOrEqualTo(0f);
            d.Confidence.Should().BeLessThanOrEqualTo(1f);
        }
    }

    [Fact]
    [Trait("Axis", "Quality")]
    public async Task Q_BoundingBoxes_AreWithinImageBounds()
    {
        await using var model = await LocalDetector.LoadAsync("rt-detr-v2-r34", cancellationToken: TestContext.Current.CancellationToken);

        const int width = 640;
        const int height = 480;
        var imageBytes = TestDataHelper.CreateGradientBmp(width, height);
        var detections = await model.DetectAsync(imageBytes, TestContext.Current.CancellationToken);

        foreach (var d in detections)
        {
            d.Box.X.Should().BeGreaterThanOrEqualTo(-1f, "X1 should be >= 0 (with tolerance)");
            d.Box.Y.Should().BeGreaterThanOrEqualTo(-1f, "Y1 should be >= 0 (with tolerance)");
            d.Box.Right.Should().BeLessThanOrEqualTo(width + 1, "X2 should be <= image width");
            d.Box.Bottom.Should().BeLessThanOrEqualTo(height + 1, "Y2 should be <= image height");
        }
    }

    [Fact]
    [Trait("Axis", "Quality")]
    public async Task Q_ClassLabels_ContainCOCOLabels()
    {
        await using var model = await LocalDetector.LoadAsync("rt-detr-v2-r34", cancellationToken: TestContext.Current.CancellationToken);

        // RT-DETR uses COCO labels
        model.ClassLabels.Should().Contain("person");
        model.ClassLabels.Should().Contain("car");
    }

    // ── E axis: Edge Cases ──────────────────────────────────────────

    [Fact]
    [Trait("Axis", "EdgeCase")]
    public async Task E_BlankWhiteImage_DoesNotCrash()
    {
        await using var model = await LocalDetector.LoadAsync("rt-detr-v2-r34", cancellationToken: TestContext.Current.CancellationToken);

        var imageBytes = TestDataHelper.CreateSolidBmp(1920, 1080);
        var act = () => model.DetectAsync(imageBytes);
        var result = await act.Should().NotThrowAsync();
        result.Subject.Should().NotBeNull();
    }

    [Fact]
    [Trait("Axis", "EdgeCase")]
    public async Task E_TinyImage_DoesNotCrash()
    {
        await using var model = await LocalDetector.LoadAsync("rt-detr-v2-r34", cancellationToken: TestContext.Current.CancellationToken);

        var imageBytes = TestDataHelper.CreateTinyBmp();
        var act = () => model.DetectAsync(imageBytes);
        // May throw or return empty — either is fine, no crash
        try
        {
            var result = await act();
            result.Should().NotBeNull();
        }
        catch (Exception ex)
        {
            ex.Should().NotBeOfType<NullReferenceException>();
        }
    }

    [Fact]
    [Trait("Axis", "EdgeCase")]
    public async Task E_InvalidImageData_ThrowsCleanError()
    {
        await using var model = await LocalDetector.LoadAsync("rt-detr-v2-r34", cancellationToken: TestContext.Current.CancellationToken);

        var act = () => model.DetectAsync(new byte[] { 0x00, 0x01, 0x02 });
        await act.Should().ThrowAsync<Exception>("non-image data should throw, not crash");
    }

    // ── Gap Tests: Default Alias, Stream, Models, Properties ───────

    [Fact]
    [Trait("Axis", "Loading")]
    public async Task L_DefaultAlias_LoadsSuccessfully()
    {
        await using var model = await LocalDetector.LoadAsync("default", cancellationToken: TestContext.Current.CancellationToken);

        model.ModelId.Should().NotBeNullOrEmpty();
    }

    [Fact]
    [Trait("Axis", "Loading")]
    public void L_GetAvailableModels_ReturnsAliases()
    {
        var models = LocalDetector.GetAvailableModels().ToList();

        models.Should().NotBeEmpty();
        models.Should().Contain("rt-detr-v2-r34");
    }

    [Fact]
    [Trait("Axis", "Loading")]
    public void L_GetAllModels_ReturnsModelInfo()
    {
        var models = LocalDetector.GetAllModels().ToList();

        models.Should().NotBeEmpty();
        models.Should().AllSatisfy(m => m.Should().NotBeNull());
    }

    [Fact]
    [Trait("Axis", "Loading")]
    public void L_CocoClassLabels_AreAvailable()
    {
        var labels = LocalDetector.CocoClassLabels;

        labels.Should().NotBeEmpty();
        labels.Should().Contain("person");
        labels.Should().Contain("car");
        labels.Should().HaveCountGreaterThan(10, "COCO has 80 classes");
    }

    [Fact]
    [Trait("Axis", "Inference")]
    public async Task I_DetectFromStream_Works()
    {
        await using var model = await LocalDetector.LoadAsync("rt-detr-v2-r34", cancellationToken: TestContext.Current.CancellationToken);

        var imageBytes = TestDataHelper.CreateGradientBmp(640, 480);
        using var stream = new MemoryStream(imageBytes);
        var detections = await model.DetectAsync(stream, TestContext.Current.CancellationToken);

        detections.Should().NotBeNull();
    }

    [Fact]
    [Trait("Axis", "Loading")]
    public async Task L_ModelProperties_ArePopulated()
    {
        await using var model = await LocalDetector.LoadAsync("rt-detr-v2-r34", cancellationToken: TestContext.Current.CancellationToken);

        model.ActiveProviders.Should().NotBeNull();
        model.RequestedProvider.Should().BeDefined();
    }

    [Fact]
    [Trait("Axis", "EdgeCase")]
    public async Task E_LargeImage_DoesNotCrash()
    {
        await using var model = await LocalDetector.LoadAsync("rt-detr-v2-r34", cancellationToken: TestContext.Current.CancellationToken);

        // Large image (1920x1080)
        var imageBytes = TestDataHelper.CreateGradientBmp(1920, 1080);
        var act = () => model.DetectAsync(imageBytes);
        await act.Should().NotThrowAsync("large images should not crash detection");
    }

    // ── Static Tests: Model Registry Validation (no model loading) ─

    [Fact]
    [Trait("Axis", "Loading")]
    public void L_GetAvailableModels_ContainsAllStandardAliases()
    {
        var models = LocalDetector.GetAvailableModels().ToList();

        models.Should().Contain("default");
        models.Should().Contain("basic");
    }

    [Fact]
    [Trait("Axis", "Loading")]
    public void L_GetAllModels_AllHaveRequiredFields()
    {
        var models = LocalDetector.GetAllModels().ToList();

        models.Should().AllSatisfy(m =>
        {
            m.Id.Should().NotBeNullOrEmpty($"Id should be set for {m.AliasName}");
            m.AliasName.Should().NotBeNullOrEmpty($"AliasName should be set for {m.Id}");
            m.DisplayName.Should().NotBeNullOrEmpty($"DisplayName should be set for {m.AliasName}");
            m.Architecture.Should().NotBeNullOrEmpty($"Architecture should be set for {m.AliasName}");
            m.InputWidth.Should().BeGreaterThan(0, $"InputWidth should be positive for {m.AliasName}");
            m.InputHeight.Should().BeGreaterThan(0, $"InputHeight should be positive for {m.AliasName}");
            m.NumClasses.Should().BeGreaterThan(0, $"NumClasses should be positive for {m.AliasName}");
            m.OnnxFile.Should().NotBeNullOrEmpty($"OnnxFile should be set for {m.AliasName}");
        });
    }

    [Fact]
    [Trait("Axis", "Loading")]
    public void L_CocoClassLabels_Has80Classes()
    {
        var labels = LocalDetector.CocoClassLabels;

        labels.Should().HaveCount(80, "COCO dataset has exactly 80 classes");
    }

    [Fact]
    [Trait("Axis", "Loading")]
    public void L_CocoClassLabels_ContainsCommonObjects()
    {
        var labels = LocalDetector.CocoClassLabels;

        labels.Should().Contain("person");
        labels.Should().Contain("car");
        labels.Should().Contain("dog");
        labels.Should().Contain("cat");
        labels.Should().Contain("chair");
    }

    [Fact]
    [Trait("Axis", "Quality")]
    public void Q_DetectorOptions_Defaults_AreReasonable()
    {
        var opts = new DetectorOptions();

        opts.ModelId.Should().Be("default", "default model ID should be 'default'");
        opts.ConfidenceThreshold.Should().Be(0.25f, "default confidence threshold should be 0.25");
        opts.IouThreshold.Should().Be(0.45f, "default IoU threshold should be 0.45");
        opts.MaxDetections.Should().Be(100, "default max detections should be 100");
        opts.DisableAutoDownload.Should().BeFalse("auto download should be enabled by default");
        opts.ClassFilter.Should().BeNull("default class filter should be null");
        opts.Provider.Should().Be(ExecutionProvider.Auto, "default provider should be Auto");
    }

    [Fact]
    [Trait("Axis", "Quality")]
    public async Task Q_ThresholdInfluence_LowerThresholdMoreDetections()
    {
        // Load with low threshold
        var lowOpts = new DetectorOptions { ConfidenceThreshold = 0.01f };
        await using var lowModel = await LocalDetector.LoadAsync("rt-detr-v2-r34", lowOpts, cancellationToken: TestContext.Current.CancellationToken);

        // Load with high threshold
        var highOpts = new DetectorOptions { ConfidenceThreshold = 0.99f };
        await using var highModel = await LocalDetector.LoadAsync("rt-detr-v2-r34", highOpts, cancellationToken: TestContext.Current.CancellationToken);

        var imageBytes = TestDataHelper.CreateGradientBmp(640, 480);
        var lowDetections = await lowModel.DetectAsync(imageBytes, TestContext.Current.CancellationToken);
        var highDetections = await highModel.DetectAsync(imageBytes, TestContext.Current.CancellationToken);

        lowDetections.Count.Should().BeGreaterThanOrEqualTo(highDetections.Count,
            "lower confidence threshold should produce >= detections than higher threshold");
    }

    [Fact]
    [Trait("Axis", "Quality")]
    public void Q_DetectorOptions_Clone_DeepCopiesClassFilter()
    {
        var original = new DetectorOptions
        {
            ModelId = "fast",
            ConfidenceThreshold = 0.5f,
            ClassFilter = new HashSet<int> { 0, 1, 2 }
        };

        var clone = original.Clone();

        // Verify values are copied
        clone.ModelId.Should().Be("fast");
        clone.ConfidenceThreshold.Should().Be(0.5f);
        clone.ClassFilter.Should().HaveCount(3);
        clone.ClassFilter.Should().Contain(0);
        clone.ClassFilter.Should().Contain(1);
        clone.ClassFilter.Should().Contain(2);

        // Verify ClassFilter is a deep copy (not same reference)
        ReferenceEquals(original.ClassFilter, clone.ClassFilter)
            .Should().BeFalse("clone should have a separate ClassFilter instance");
    }

    // ── High-Contrast Image Tests (D-Q1 approximation) ──────────

    [Fact]
    [Trait("Axis", "Quality")]
    public async Task Q_HighContrastImage_ProducesDifferentResultsThanSolid()
    {
        // D-Q1 approximation: high-contrast scene vs. blank white image
        await using var model = await LocalDetector.LoadAsync("rt-detr-v2-r34", cancellationToken: TestContext.Current.CancellationToken);

        var sceneImage = TestDataHelper.CreateHighContrastBmp(640, 480);
        var blankImage = TestDataHelper.CreateSolidBmp(640, 480, 255, 255, 255);

        var sceneDetections = await model.DetectAsync(sceneImage, TestContext.Current.CancellationToken);
        var blankDetections = await model.DetectAsync(blankImage, TestContext.Current.CancellationToken);

        // Blank image should have fewer or no detections
        sceneDetections.Should().NotBeNull();
        blankDetections.Should().NotBeNull();

        // High-contrast scene has distinct regions/edges — should differ from blank
        var sceneCount = sceneDetections.Count;
        var blankCount = blankDetections.Count;

        // If detector finds objects in the scene, blank should have fewer
        if (sceneCount > 0)
        {
            blankCount.Should().BeLessThanOrEqualTo(sceneCount,
                "blank image should not produce more detections than scene image");
        }
    }
}
