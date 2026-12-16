public class NeuronNetwork {

    private NeuronLayer[] layers;

    public NeuronNetwork(int[] layerNums){
        int layerNum = layerNums.length - 1;
        if (layerNum < 1) throw new RuntimeException("Neural network cannot have less than 1 layer!");

        layers = new NeuronLayer[layerNum];
        for (int i = 0; i < layerNum; i++) {
            int inputNum = layerNums[i];
            int outputNum = layerNums[i + 1];
            layers[i] = new NeuronLayer(inputNum, outputNum);
        }
    }

    public double[] calculateOutput(double[] input){
        double[] output = input;
        for (int i = 0; i < layers.length; i++) {
            output = layers[i].calculateOutput(output);
        }
        return output;
    }

    public static double calculateCost(double[] output, double label){
        double cost = 0;
        for (int i = 0; i < output.length; i++) {
            double expected = (i == label? 1.0: 0.0);
            cost += (output[i] - expected) * (output[i] - expected);
        }
        return cost;
    }
}
