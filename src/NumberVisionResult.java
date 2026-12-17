public class NumberVisionResult {
    private final int value;
    private final double confidence;

    public NumberVisionResult(int value, double confidence){
        this.value = value;
        this.confidence = confidence;
    }

    public int getValue() {
        return value;
    }

    public double getConfidence() {
        return confidence;
    }
}
