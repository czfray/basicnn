import java.util.ArrayList;

public class NeuronNetwork {

    private NeuronLayer[] layers;

    public NeuronNetwork(int[] layerNums, boolean randomise){
        int layerNum = layerNums.length - 1;
        if (layerNum < 1) throw new RuntimeException("Neural network cannot have less than 1 layer!");

        layers = new NeuronLayer[layerNum];
        for (int i = 0; i < layerNum; i++) {
            int inputNum = layerNums[i];
            int outputNum = layerNums[i + 1];
            layers[i] = new NeuronLayer(inputNum, outputNum, randomise);
        }
    }

    public NeuronNetwork(NeuronLayer[] layers){
        this.layers = layers;
    }

    public ArrayList<double[]> calculateOutput(double[] input){
        ArrayList<double[]> outputs = new ArrayList<>();
        double[] output = input;
        for (int i = 0; i < layers.length; i++) {
            output = layers[i].calculateOutput(output);
            outputs.add(output);
        }
        return outputs;
    }

    public void add(NeuronNetwork other, double weight){
        for (int i = 0; i < layers.length; i++) {
            NeuronLayer layer = layers[i];
            NeuronLayer otherLayer = other.layers[i];
            layer.add(otherLayer, weight);
        }
    }

    public void minus(NeuronNetwork other, double weight){
        for (int i = 0; i < layers.length; i++) {
            NeuronLayer layer = layers[i];
            NeuronLayer otherLayer = other.layers[i];
            layer.minus(otherLayer, weight);
        }
    }

    public NeuronLayer getLayer(int i){
        return layers[i];
    }
}
