import java.io.IOException;

public class Trainer {

    public static int BATCH_SIZE = 100;

    private ImageSet images;
    private NeuronNetwork network;

    public Trainer() throws IOException {
        images = new ImageSet("./mnist/train-images-idx3-ubyte", "./mnist/train-labels-idx1-ubyte");
        network = new NeuronNetwork(new int[] {28 * 28, 16, 16, 10});
    }

    public void train(){
        //looping 60000/100 times
            //calculate average of cost among 100 images calculate
            //update all weights of the network with the cost

        for (int i = 0; i < images.getSize(); i += BATCH_SIZE) {
            int batchSize = Math.min(images.getSize() - i, BATCH_SIZE);
            double batchCost = 0;
            double batchCostGrad = 0;
            for (int j = 0; j < BATCH_SIZE; j++) {
                Image image = images.getImage(i + j);
                double[] output = network.calculateOutput(image.getData());
                batchCost += calculateCost(output, image.getLabel());
            }
        }
    }

    private double calculateCost(double[] output, double label){
        double cost = 0;
        for (int i = 0; i < output.length; i++) {
            double expected = (i == label? 1.0: 0.0);
            cost += (output[i] - expected) * (output[i] - expected);
        }
        return cost;
    }
}
