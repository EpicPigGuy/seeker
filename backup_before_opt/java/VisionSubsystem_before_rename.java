package frc.robot.subsystems;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import edu.wpi.first.networktables.NetworkTableInstance;
import edu.wpi.first.networktables.StringSubscriber;
import edu.wpi.first.networktables.TimestampedString;
import edu.wpi.first.wpilibj.RobotController;
import edu.wpi.first.wpilibj.Timer;
import edu.wpi.first.wpilibj.smartdashboard.SmartDashboard;
import edu.wpi.first.wpilibj2.command.SubsystemBase;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Optional;

/**
 * Receives detections from the Orange Pi (webgui.py) over NetworkTables.
 *
 * <p>The Pi publishes one JSON string per camera frame to "Testeye/Frame":
 *
 * <pre>
 * {"frame_id": 1234, "latency_ms": 18.4, "calibrated": true,
 *  "targets": [{"id":0, "label":"cone", "confidence":0.91, "h_x":0.42, "h_y":2.15}]}
 * </pre>
 *
 * h_x / h_y are ground-plane meters from the calibration points (see
 * calibrate.json, set up on the dashboard's Calibration page), not field coordinates.
 * If the Pi has no ground calibration yet, "calibrated" is false and h_x/h_y are 0 --
 * check {@link #isCalibrated()} before driving to a position.
 *
 * <p>Usage:
 *
 * <pre>
 * private final VisionSubsystem vision = new VisionSubsystem();
 * vision.getBestTarget().ifPresent(t -&gt; drive.aimAt(t.hX(), t.hY()));
 * </pre>
 *
 * <p>If the project fails to compile on the Jackson imports, add to build.gradle:
 * {@code implementation "com.fasterxml.jackson.core:jackson-databind:2.15.2"}
 */
public class VisionSubsystem extends SubsystemBase {

  /** One detection. */
  public record Target(int id, String label, double confidence, double hX, double hY) {}

  /** Ignore data older than this (Pi crashed, cable out, ...). */
  private static final double STALE_AFTER_SECONDS = 0.25;

  private final ObjectMapper mapper = new ObjectMapper();
  private final StringSubscriber frameSub =
      NetworkTableInstance.getDefault().getTable("Testeye").getStringTopic("Frame").subscribe("");

  private List<Target> targets = Collections.emptyList();
  private long lastFrameId = -1;
  private long lastNtTimestampMicros = 0;
  private double latencySeconds = 0.0;
  private boolean calibrated = false;
  private double lastUpdateFpgaSeconds = Double.NEGATIVE_INFINITY;
  private int framesReceived = 0;

  @Override
  public void periodic() {
    // getAtomic gives us the value AND the time the Pi sent it, in one call.
    TimestampedString sample = frameSub.getAtomic();
    if (sample.timestamp != 0 && sample.timestamp != lastNtTimestampMicros && !sample.value.isEmpty()) {
      lastNtTimestampMicros = sample.timestamp;
      parse(sample.value);
    }

    SmartDashboard.putBoolean("Vision/HasTargets", hasTargets());
    SmartDashboard.putNumber("Vision/TargetCount", getTargets().size());
    SmartDashboard.putNumber("Vision/AgeMs", getAgeSeconds() * 1000.0);
    SmartDashboard.putNumber("Vision/LatencyMs", latencySeconds * 1000.0);
    SmartDashboard.putNumber("Vision/FramesReceived", framesReceived);
    SmartDashboard.putNumber("Vision/LastFrameId", lastFrameId);
    SmartDashboard.putBoolean("Vision/Calibrated", calibrated);
  }

  private void parse(String json) {
    try {
      JsonNode root = mapper.readTree(json);
      // NT already delivers updates in order, and the Pi's frame_id restarts at 1 whenever
      // it reboots, so don't try to filter on frame_id here -- just log it.
      List<Target> parsed = new ArrayList<>();
      for (JsonNode node : root.path("targets")) {
        parsed.add(
            new Target(
                node.path("id").asInt(),
                node.path("label").asText(""),
                node.path("confidence").asDouble(),
                node.path("h_x").asDouble(),
                node.path("h_y").asDouble()));
      }

      targets = parsed;
      lastFrameId = root.path("frame_id").asLong(-1);
      latencySeconds = root.path("latency_ms").asDouble(0.0) / 1000.0;
      calibrated = root.path("calibrated").asBoolean(true); // older Pi code had no flag
      lastUpdateFpgaSeconds = Timer.getFPGATimestamp();
      framesReceived++;
    } catch (Exception e) {
      // Bad JSON must never crash the robot loop; keep the previous data (it will go stale).
      SmartDashboard.putString("Vision/ParseError", e.getMessage());
    }
  }

  /** Seconds since the last frame arrived from the Pi. Huge if we never got one. */
  public double getAgeSeconds() {
    return Timer.getFPGATimestamp() - lastUpdateFpgaSeconds;
  }

  /** True while the Pi is sending frames (even if a frame had zero detections). */
  public boolean isConnected() {
    return getAgeSeconds() < STALE_AFTER_SECONDS;
  }

  /** False if the Pi has no ground calibration, so hX/hY are meaningless (sent as 0). */
  public boolean isCalibrated() {
    return calibrated;
  }

  /** True if the latest fresh frame contains at least one target. */
  public boolean hasTargets() {
    return isConnected() && !targets.isEmpty();
  }

  /** All targets in the latest fresh frame (empty if stale). */
  public List<Target> getTargets() {
    return isConnected() ? targets : Collections.emptyList();
  }

  /** The highest-confidence target, if any. */
  public Optional<Target> getBestTarget() {
    return getTargets().stream().max((a, b) -> Double.compare(a.confidence(), b.confidence()));
  }

  /** The highest-confidence target with the given label (e.g. "cone"), if any. */
  public Optional<Target> getBestTarget(String label) {
    return getTargets().stream()
        .filter(t -> t.label().equals(label))
        .max((a, b) -> Double.compare(a.confidence(), b.confidence()));
  }

  /** Camera-capture -> robot-code delay in seconds (Pi-side latency only). */
  public double getLatencySeconds() {
    return latencySeconds;
  }

  /**
   * FPGA timestamp of when the camera image was actually taken, for pose estimators:
   * {@code poseEstimator.addVisionMeasurement(pose, vision.getCaptureTimestampSeconds())}.
   * Includes the Pi's processing latency but not exposure/USB time.
   */
  public double getCaptureTimestampSeconds() {
    // NT timestamps are in the server's (roboRIO's) clock, which is the FPGA clock.
    return lastNtTimestampMicros / 1e6 - latencySeconds;
  }

  /** Sanity check for debugging clock offsets: should be small and positive. */
  public double getNtTimestampAgeSeconds() {
    return (RobotController.getFPGATime() - lastNtTimestampMicros) / 1e6;
  }
}
