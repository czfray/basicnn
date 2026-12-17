import java.io.*;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;

public class NeuronNetwork {

    public static int BATCH_SIZE = 64;
    public static double LEARNING_RATE_START = 0.1;
    public static double LEARNING_RATE_DECAY = 0.95;

    private NeuronLayer[] layers;
    private int[] structure;
    private double learningRate;

    public NeuronNetwork(int[] structure, boolean randomise){
        int layerNum = structure.length - 1;
        if (layerNum < 1) throw new RuntimeException("Neural network cannot have less than 1 layer!");

        this.structure = structure;
        this.layers = new NeuronLayer[layerNum];
        this.learningRate = LEARNING_RATE_START;
        for (int i = 0; i < layerNum; i++) {
            int inputNum = structure[i];
            int outputNum = structure[i + 1];
            layers[i] = new NeuronLayer(inputNum, outputNum, randomise);
        }
    }

    public NeuronNetwork(int[] structure, NeuronLayer[] layers){
        this.layers = layers;
        this.structure = structure;
        learningRate = LEARNING_RATE_START;
    }

    public ArrayList<double[]> calculateOutput(double[] input){
        ArrayList<double[]> outputs = new ArrayList<>();
        double[] output = input;
        for (int i = 0; i < layers.length; i++) {
            output = layers[i].calculateOutput(output, i == layers.length - 1);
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

    public void train(ImageSet trainImages){
        trainImages.shuffle();
        for (int i = 0; i < trainImages.getSize(); i += BATCH_SIZE) {
            //For a batch of image
            int batchSize = Math.min(trainImages.getSize() - i, BATCH_SIZE);
            double batchCost = 0;
            NeuronNetwork batchDeltasNetwork = new NeuronNetwork(structure, false);

            for (int j = 0; j < batchSize; j++) {
                //For an image
                Image image = trainImages.getImage(i + j);
                ArrayList<double[]> outputs = this.calculateOutput(image.getData());
                batchCost += calculateCost(outputs.getLast(), image.getLabel()) / batchSize;

                NeuronLayer[] imageDeltas = new NeuronLayer[outputs.size()];
                for (int k = outputs.size() - 1; k >= 0; k--) {
                    //For every layer
                    double[] layerOutput = outputs.get(k);
                    double[] lastLayerOutput = k >= 1? outputs.get(k - 1): image.getData();
                    double[] deltas = new double[layerOutput.length];
                    double[][] deltaWeights = new double[layerOutput.length][lastLayerOutput.length];

                    for (int l = 0; l < layerOutput.length; l++) {
                        //For each neuron
                        double outputValue = layerOutput[l];
                        double delta;
                        if (k == outputs.size() - 1){
                            double expectedValue = (l == image.getLabel()? 1.0: 0.0);
                            delta = outputValue - expectedValue;
                        } else {
                            double deltaSigmoid = outputValue * (1 - outputValue);
                            double deltaCost = 0;
                            double[] nextLayerDeltas = imageDeltas[k + 1].getBiases();
                            double[][] nextLayerWeights = this.getLayer(k + 1).getWeights();
                            for (int m = 0; m < nextLayerWeights.length; m++) {
                                deltaCost += nextLayerDeltas[m] * nextLayerWeights[m][l];
                            }
                            delta = deltaSigmoid * deltaCost;
                        }

                        double[] deltaWeight = new double[lastLayerOutput.length];
                        for (int m = 0; m < lastLayerOutput.length; m++) {
                            //For each weight
                            deltaWeight[m] = delta * lastLayerOutput[m];
                        }
                        deltas[l] = delta;
                        deltaWeights[l] = deltaWeight;
                    }

                    NeuronLayer deltaLayer = new NeuronLayer(deltaWeights, deltas);
                    imageDeltas[k] = deltaLayer;
                }
                batchDeltasNetwork.add(new NeuronNetwork(structure, imageDeltas), 1.0 / batchSize);
                //System.out.println("-> Processed " + (i + j) + " image.");
            }
            this.minus(batchDeltasNetwork, learningRate);
            if (i % 2048 == 0) System.out.println("-> Batch " + i + " finished: Cost " + batchCost);
        }
    }

    public void trainNTimes(int n, ImageSet trainImages){
        for (int i = 0; i < n; i++) {
            System.out.println("Starting the process the " + (i+1) + "th time.");
            train(trainImages);
            learningRate *= LEARNING_RATE_DECAY;
        }
        System.out.println("Training finish.");
    }

    private double calculateCost(double[] output, int label){
        return -Math.log(Math.max(output[label], 1e-15));
    }

    public void save(String path) throws IOException {
        Files.createDirectories(Path.of(path).getParent());
        try (DataOutputStream file = new DataOutputStream(
                new BufferedOutputStream(new FileOutputStream(path)))) {

            file.writeInt(layers.length);
            for (NeuronLayer layer : layers) {
                double[][] layerWeights = layer.getWeights();
                double[] layerBiases = layer.getBiases();

                file.writeInt(layerWeights.length);
                file.writeInt(layerWeights[0].length);
                for (int i = 0; i < layerWeights.length; i++) {
                    for (int j = 0; j < layerWeights[i].length; j++) {
                        file.writeDouble(layerWeights[i][j]);
                    }
                    file.writeDouble(layerBiases[i]);
                }
            }

        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }

    public static NeuronNetwork load(String path){
        try (DataInputStream file = new DataInputStream(
                new BufferedInputStream(new FileInputStream(path)))) {

            int layerNum = file.readInt();
            int[] structure = new int[layerNum];
            NeuronLayer[] layers = new NeuronLayer[layerNum];

            for (int i = 0; i < layerNum; i++) {
                int layerSize = file.readInt();
                int prevLayerSize = file.readInt();
                structure[i] = layerSize;

                double[][] layerWeights = new double[layerSize][prevLayerSize];
                double[] layerBiases = new double[layerSize];

                for (int j = 0; j < layerSize; j++) {
                    for (int k = 0; k < prevLayerSize; k++) {
                        layerWeights[j][k] = file.readDouble();
                    }
                    layerBiases[j] = file.readDouble();
                }

                layers[i] = new NeuronLayer(layerWeights, layerBiases);
            }
            return new NeuronNetwork(structure, layers);

        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }

}
