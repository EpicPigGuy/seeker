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
import java.util.Comparator;
import java.util.List;
import java.util.Optional;


public class TesteyeSubsystem extends SubsystemBase {

  /**
   * One detection, on the floor in meters relative to the camera (hX = sideways, right is +;
   * hY = straight ahead).
   *
   * <p>track: the same number for the same object from frame to frame (0 = unknown), so you
   * can keep following one object. clipped: the object is cut off by an edge of the picture, so
   * hX/hY are only approximate.
   *
   * <p>cutOffBelow: the object runs off the BOTTOM of the picture. It is still a target, and a
   * close one: hX/hY is the nearest floor the camera can see, and the object is at least that
   * close. getClosestTarget() picks these first.
   */
  public record Target(
      int id,
      String label,
      double confidence,
      double hX,
      double hY,
      int track,
      boolean clipped,
      boolean cutOffBelow) {

    /**
     * Straight-line floor distance from the camera, in meters. For a target that is cut off
     * below, this is an upper bound: the real distance is this or less.
     */
    public double distance() {
      return Math.hypot(hX, hY);
    }
  }

  /**
   * Nearest first. Targets cut off below come before everything fully in view: they reach past
   * the bottom of the picture, so they are closer than anything the camera sees whole.
   */
  private static final Comparator<Target> NEAREST_FIRST =
      Comparator.comparing((Target t) -> !t.cutOffBelow())
          .thenComparingDouble(Target::distance);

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
    TimestampedString sample = frameSub.getAtomic();
    if (sample.timestamp != 0 && sample.timestamp != lastNtTimestampMicros && !sample.value.isEmpty()) {
      lastNtTimestampMicros = sample.timestamp;
      parse(sample.value);
    }

    SmartDashboard.putBoolean("Testeye/HasTargets", hasTargets());
    SmartDashboard.putNumber("Testeye/TargetCount", getTargets().size());
    SmartDashboard.putNumber("Testeye/AgeMs", getAgeSeconds() * 1000.0);
    SmartDashboard.putNumber("Testeye/LatencyMs", latencySeconds * 1000.0);
    SmartDashboard.putNumber("Testeye/FramesReceived", framesReceived);
    SmartDashboard.putNumber("Testeye/LastFrameId", lastFrameId);
    SmartDashboard.putBoolean("Testeye/Calibrated", calibrated);
  }

  private void parse(String json) {
    try {
      JsonNode root = mapper.readTree(json);
      // NT already delivers updates in order, and the Pi's frame_id restarts at 1 whenever
      // it reboots, so don't try to filter on frame_id here -- just log it.
      List<Target> parsed = new ArrayList<>();
      for (JsonNode node : root.path("targets")) {
        // valid=false: the box doesn't land on the floor (above the horizon / far outside the
        // calibrated area), so it has no usable position. Older Pi code had no flag.
        if (!node.path("valid").asBoolean(true)) {
          continue;
        }
        parsed.add(
            new Target(
                node.path("id").asInt(),
                node.path("label").asText(""),
                node.path("confidence").asDouble(),
                node.path("h_x").asDouble(),
                node.path("h_y").asDouble(),
                node.path("track").asInt(0),
                node.path("clipped").asBoolean(false),
                node.path("cut_bottom").asBoolean(false)));
      }

      targets = parsed;
      lastFrameId = root.path("frame_id").asLong(-1);
      latencySeconds = root.path("latency_ms").asDouble(0.0) / 1000.0;
      calibrated = root.path("calibrated").asBoolean(true); // older Pi code had no flag
      lastUpdateFpgaSeconds = Timer.getFPGATimestamp();
      framesReceived++;
    } catch (Exception e) {
      // Bad JSON must never crash the robot loop; keep the previous data (it will go stale).
      SmartDashboard.putString("Testeye/ParseError", e.getMessage());
    }
  }

  public double getAgeSeconds() {
    return Timer.getFPGATimestamp() - lastUpdateFpgaSeconds;
  }

  public boolean isConnected() {
    return getAgeSeconds() < STALE_AFTER_SECONDS;
  }

  public boolean isCalibrated() {
    return calibrated;
  }

  /** True when there are fresh targets with real floor positions (connected AND calibrated). */
  public boolean hasTargets() {
    return !getTargets().isEmpty();
  }

  /**
   * Fresh targets with usable floor positions. Empty when the Pi is not calibrated (or its
   * calibration doesn't match the camera's resolution), because every position would be 0, 0.
   */
  public List<Target> getTargets() {
    return isConnected() && calibrated ? targets : Collections.emptyList();
  }

  /** The most confident target. */
  public Optional<Target> getBestTarget() {
    return getTargets().stream().max(Comparator.comparingDouble(Target::confidence));
  }

  /** The most confident target with this label. */
  public Optional<Target> getBestTarget(String label) {
    return getTargets().stream()
        .filter(t -> t.label().equals(label))
        .max(Comparator.comparingDouble(Target::confidence));
  }

  /**
   * The target nearest the camera: usually the one to go and collect. A target cut off at the
   * bottom of the picture counts as nearer than any target fully in view.
   */
  public Optional<Target> getClosestTarget() {
    return getTargets().stream().min(NEAREST_FIRST);
  }

  /** The target with this label nearest the camera (cut-off-below targets first). */
  public Optional<Target> getClosestTarget(String label) {
    return getTargets().stream().filter(t -> t.label().equals(label)).min(NEAREST_FIRST);
  }

  /** All targets, nearest first (cut-off-below targets first). */
  public List<Target> getTargetsNearestFirst() {
    return getTargets().stream().sorted(NEAREST_FIRST).toList();
  }

  /** The target with this track number, if it is still in view. */
  public Optional<Target> getTrackedTarget(int track) {
    return track == 0
        ? Optional.empty()
        : getTargets().stream().filter(t -> t.track() == track).findFirst();
  }

  public double getLatencySeconds() {
    return latencySeconds;
  }


  public double getCaptureTimestampSeconds() {
    return lastNtTimestampMicros / 1e6 - latencySeconds;
  }

  public double getNtTimestampAgeSeconds() {
    return (RobotController.getFPGATime() - lastNtTimestampMicros) / 1e6;
  }
}
