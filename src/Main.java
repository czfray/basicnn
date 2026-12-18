import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.Scanner;

public class Main{

    private static NumberVision nv;
    private static ImageSet trainImages;
    private static ImageSet testImages;

    public static void main(String[] args){
        init();

        Scanner scanner = new Scanner(System.in);
        while (true){
            System.out.println();
            System.out.println("Ray's Number Vision");
            System.out.println("===========================");
            System.out.println("0. Exit");
            System.out.println("1. Load a model");
            System.out.println("2. Train a model");
            System.out.println("3. Test the model");
            System.out.println("4. Test a preset image");
            System.out.println("5. Test a custom image");
            System.out.println("===========================");

            System.out.print("> ");
            String command = scanner.nextLine();
            switch (command){
                default:
                    System.out.println("Invalid command.");
                    break;
                case "0":
                    return;
                case "1":
                    System.out.print("Load path: ");
                    String path = scanner.nextLine();
                    load(path);
                    break;
                case "2":
                    System.out.print("Training times (int): ");
                    try{
                        int times = Integer.parseInt(scanner.nextLine());
                        train(times);
                    } catch (Exception e){
                        System.out.println("Invalid input.");
                    }
                    break;
                case "3":
                    test();
                    break;
                case "4":
                    System.out.print("Test image index (int): ");
                    try{
                        int index = Integer.parseInt(scanner.nextLine());
                        testParticular(index);
                    } catch (Exception e){
                        System.out.println("Invalid input.");
                    }
                    break;
                case "5":
                    System.out.print("Custom image path: ");
                    String testImagePath = scanner.nextLine();
                    testCustom(testImagePath);
                    break;
            }
        }

    }

    private static void init(){
        nv = new NumberVision();
        trainImages = null;
        testImages = null;
    }

    private static void load(String path){
        if (nv.load(path)) System.out.println("Successfully loaded model: " + path);
        else System.out.println("Cannot load model: " + path);
    }

    private static void train(int times){
        if (trainImages == null) {
            try {
                trainImages = new ImageSet("./mnist/train-images-idx3-ubyte", "./mnist/train-labels-idx1-ubyte");
            } catch (IOException e) {
                System.out.println("An IO error occurred, interrupted the training.");
                return;
            }
        }

        nv.train(times, trainImages);
        try {
            nv.save("./saves/" + LocalDateTime.now().format(
                    DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss")));
        } catch (IOException e) {
            System.out.println("An IO error occurred, interrupted the saving of training data.");
        }
    }

    private static void loadTestImages(){
        if (testImages == null) {
            try {
                testImages = new ImageSet("./mnist/t10k-images-idx3-ubyte", "./mnist/t10k-labels-idx1-ubyte");
            } catch (IOException e) {
                System.out.println("An IO error occurred, interrupted the loading of testing data.");
                return;
            }
        }
    }

    private static void test(){
        if (!nv.isInitialised()){
            System.out.println("Network is not initialised, cannot test.");
            return;
        }

        loadTestImages();
        nv.test(testImages);
    }

    private static void testParticular(int index){
        if (!nv.isInitialised()){
            System.out.println("Network is not initialised, cannot test.");
            return;
        }

        loadTestImages();
        if (index >= testImages.getSize()){
            System.out.println("Index is out of bounds.");
            return;
        }

        Image testImage = testImages.getImage(index);
        testImage.print();
        NumberVisionResult result = nv.guessNum(testImage);
        System.out.printf("Bot > I think this is a %d with %.2f%% confidence.%n", result.getValue(), result.getConfidence());
    }

    private static Image loadCustomTestImage(String path){
        try {
            BufferedImage image = ImageIO.read(new File(path));
            int rowNum = image.getHeight();
            int colNum = image.getWidth();
            Image newImage = new Image(rowNum, colNum);

            for (int i = 0; i < rowNum; i++) {
                for (int j = 0; j < colNum; j++) {
                    int pixel = image.getRGB(j, i);
                    int r = (pixel >>> 16) & 0xFF;
                    int g = (pixel >>> 8) & 0xFF;
                    int b = (pixel) & 0xFF;
                    newImage.setPixel(i, j, ((r + b + g) / 3.0) / 255.0);
                }
            }
            return newImage;
        } catch (IOException e) {
            System.out.println("Cannot load image, IO error occurred.");
            return null;
        }
    }

    private static void testCustom(String path){
        if (!nv.isInitialised()){
            System.out.println("Network is not initialised, cannot test.");
            return;
        }

        Image testImage = loadCustomTestImage(path);
        if (testImage == null) return;

        testImage.print();
        NumberVisionResult result = nv.guessNum(testImage);
        System.out.printf("Bot > I think this is a %d with %.2f%% confidence.%n", result.getValue(), result.getConfidence());
    }
}