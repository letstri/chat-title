#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

// The text in the image at `path`, one recognized line a line, top to bottom; "" when none.
// The caller frees it.
char *image_text(const char *path) {
    @autoreleasepool {
        NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        VNRecognizeTextRequest *req = [[VNRecognizeTextRequest alloc] init];
        req.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
        req.usesLanguageCorrection = YES;
        if (@available(macOS 13.0, *)) req.automaticallyDetectsLanguage = YES;
        VNImageRequestHandler *h = [[VNImageRequestHandler alloc] initWithURL:url options:@{}];
        NSMutableString *out = [NSMutableString string];
        if ([h performRequests:@[req] error:nil]) {
            NSArray<VNRecognizedTextObservation *> *obs = [req.results sortedArrayUsingComparator:^NSComparisonResult(VNRecognizedTextObservation *a, VNRecognizedTextObservation *b) {
                CGFloat ya = a.boundingBox.origin.y + a.boundingBox.size.height, yb = b.boundingBox.origin.y + b.boundingBox.size.height;
                if (fabs(ya - yb) > 0.01) return ya > yb ? NSOrderedAscending : NSOrderedDescending;
                return a.boundingBox.origin.x < b.boundingBox.origin.x ? NSOrderedAscending : NSOrderedDescending;
            }];
            for (VNRecognizedTextObservation *o in obs) {
                VNRecognizedText *t = [o topCandidates:1].firstObject;
                if (t) [out appendFormat:@"%@\n", t.string];
            }
        }
        return strdup(out.UTF8String);
    }
}

// A command line around it: clang -fobjc-arc ocr.m -framework Foundation -framework Vision -o ocr
// ./ocr shot.png prints the text, ready to pass to title(message, [text]).
int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        char *t = image_text(argv[i]);
        fputs(t, stdout);
        free(t);
    }
    return 0;
}
