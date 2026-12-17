import java.io.IOException;

public class NumberVision {
    public static int INPUT_LAYER_SIZE = 28 * 28;
    public static int[] NETWORK_STRUCT = new int[] {INPUT_LAYER_SIZE, 64, 32, 10};

    private NeuronNetwork network;

    public void train(int times, ImageSet trainImages){
        network = new NeuronNetwork(NETWORK_STRUCT, true);
        network.trainNTimes(times, trainImages);
    }

    public void test(ImageSet testImages){
        int correctResult = 0;

        for (int i = 0; i < testImages.getSize(); i++) {
            Image testImage = testImages.getImage(i);
            int answer = testImage.getLabel();
            int guess = guessNum(testImage).getValue();
            if (answer == guess) {
                correctResult++;
                System.out.printf("-> %d/%d result correct! Guessed %d, Actual %d.%n", i, testImages.getSize(), guess, answer);
            } else {
                System.out.printf("-> %d/%d result wrong. Guessed %d, Actual %d.%n", i, testImages.getSize(), guess, answer);
            }
        }

        double accuracy = ((double) correctResult) * 100.0 / testImages.getSize();
        System.out.println("Testing finished. Accuracy: " + accuracy + "%");
    }

    public NumberVisionResult guessNum(Image image){
        double[] networkOutput = network.calculateOutput(image.getData()).getLast();
        int guess = 0;
        for (int i = 1; i < 10; i++) {
            if (networkOutput[i] > networkOutput[guess]){
                guess = i;
            }
        }
        return new NumberVisionResult(guess, networkOutput[guess] * 100);
    }

    public boolean load(String path){
        try {
            network = NeuronNetwork.load(path);
            return true;
        } catch (Exception e){
            network = null;
            return false;
        }
    }

    public void save(String path) throws IOException {
        network.save(path);
    }

    public boolean isInitialised(){
        return network != null;
    }

}
