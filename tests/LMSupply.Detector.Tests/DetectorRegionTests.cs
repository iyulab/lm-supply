using AwesomeAssertions;
using LMSupply.Detector.Core;
using LMSupply.Vision;
using Xunit;

namespace LMSupply.Detector.Tests;

/// <summary>
/// Looking at one region: the right pixels reach the model, and what it finds comes back in pixels of the whole image.
/// </summary>
public class DetectorRegionTests
{
    // Every pixel says where it is.
    private static RgbImage Coordinates(int width, int height)
    {
        var image = new RgbImage(width, height);
        for (var y = 0; y < height; y++)
            for (var x = 0; x < width; x++)
                image[x, y] = ((byte)(x + 1), (byte)(y + 1), 255);
        return image;
    }

    [Fact]
    public void A_region_inside_the_image_is_cut_out()
    {
        var (crop, x, y) = OnnxDetectorModel.CropRegion(Coordinates(20, 10), new BoundingBox(5, 2, 6, 4));

        (crop.Width, crop.Height, x, y).Should().Be((6, 4, 5, 2));
        crop[0, 0].Should().Be(((byte)6, (byte)3, (byte)255));
        crop[5, 3].Should().Be(((byte)11, (byte)6, (byte)255));
    }

    [Fact]
    public void What_lies_past_the_border_is_black()
    {
        var (crop, x, y) = OnnxDetectorModel.CropRegion(Coordinates(20, 10), new BoundingBox(-3, -2, 30, 15));

        (crop.Width, crop.Height, x, y).Should().Be((30, 15, -3, -2));
        crop[2, 5].Should().Be(((byte)0, (byte)0, (byte)0));
        crop[3, 1].Should().Be(((byte)0, (byte)0, (byte)0));
        crop[3, 2].Should().Be(((byte)1, (byte)1, (byte)255));
        crop[22, 11].Should().Be(((byte)20, (byte)10, (byte)255));
        crop[23, 11].Should().Be(((byte)0, (byte)0, (byte)0));
    }

    [Fact]
    public void A_region_between_pixels_is_widened_to_whole_ones()
    {
        var (crop, x, y) = OnnxDetectorModel.CropRegion(Coordinates(20, 10), new BoundingBox(1.6f, 2.5f, 3f, 3f));

        (x, y, crop.Width, crop.Height).Should().Be((1, 2, 4, 4));
    }

    [Theory]
    [InlineData(0, 0, 0, 5)]
    [InlineData(0, 0, float.NaN, 5)]
    [InlineData(float.NaN, 0, 5, 5)]
    [InlineData(20, 0, 5, 5)]
    [InlineData(0, 0, 81, 5)]
    public void A_region_that_is_empty_misses_the_image_or_is_far_larger_is_refused(float x, float y, float width, float height)
    {
        var act = () => OnnxDetectorModel.CropRegion(Coordinates(20, 10), new BoundingBox(x, y, width, height));

        act.Should().Throw<ArgumentOutOfRangeException>().Which.ParamName.Should().Be("region");
    }

    [Fact]
    public void A_detection_comes_back_in_pixels_of_the_image_with_its_box_inside_it()
    {
        var inCrop = new DetectionResult(0, "person", 0.9f, new BoundingBox(0, 0, 50, 50), [new Keypoint(1, 2, 0.8f)]);

        var detection = OnnxDetectorModel.FromRegion(inCrop, -10, 30, 100, 60);

        detection.Box.Should().Be(new BoundingBox(0, 30, 40, 30));
        detection.Keypoints.Should().Equal(new Keypoint(-9, 32, 0.8f));
        detection.Confidence.Should().Be(0.9f);
    }

    [Fact]
    public void The_pose_region_is_a_square_around_the_skeleton()
    {
        var person = new DetectionResult(0, "person", 0.9f, new BoundingBox(10, 20, 40, 100), [new Keypoint(1, 2, 0.8f)]);

        var region = person.GetPoseRegion();

        region.Width.Should().BeApproximately(130f, 1e-3f);
        region.Height.Should().Be(region.Width);
        region.CenterX.Should().BeApproximately(30f, 1e-3f);
        region.CenterY.Should().BeApproximately(70f, 1e-3f);
    }

    [Fact]
    public void A_detection_without_keypoints_has_no_pose_region()
    {
        var act = () => new DetectionResult(0, "car", 0.9f, new BoundingBox(0, 0, 5, 5)).GetPoseRegion();

        act.Should().Throw<InvalidOperationException>();
    }

    [Theory]
    [InlineData("default")]
    [InlineData("face")]
    [InlineData("pose-multi")]
    public async Task A_second_look_is_refused_by_models_that_do_not_follow_one_person(string alias)
    {
        var act = () => LocalDetector.LoadAsync(
            alias, new DetectorOptions { PoseSecondLook = true, DisableAutoDownload = true }, cancellationToken: TestContext.Current.CancellationToken);

        (await act.Should().ThrowAsync<NotSupportedException>()).Which.Message.Should().Contain(alias);
    }

    [Fact]
    public void Cloned_options_keep_the_second_look() =>
        new DetectorOptions { PoseSecondLook = true }.Clone().PoseSecondLook.Should().BeTrue();
}
