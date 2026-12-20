// Match the pinned tokenizer's isolated Split before Sushi's byte-level BPE.
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>

size_t glimmer_split(const char *bytes, size_t size, size_t *ends) {
  @autoreleasepool {
    static NSRegularExpression *pattern;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
      pattern = [NSRegularExpression
          regularExpressionWithPattern:
              @"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*["
              @"\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^"
              @"\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{"
              @"Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{"
              @"1,3}| "
              @"?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
                               options:0
                                 error:NULL];
    });
    NSString *text = [[NSString alloc] initWithBytes:bytes
                                              length:size
                                            encoding:NSUTF8StringEncoding];
    if (!text || !pattern)
      return 0;
    size_t count = 0, used = 0, pos = 0;
    for (NSTextCheckingResult *m in
         [pattern matchesInString:text
                          options:0
                            range:NSMakeRange(0, text.length)]) {
      if (m.range.location != pos || !m.range.length)
        return 0;
      pos = NSMaxRange(m.range);
      used += [[text substringWithRange:m.range]
          lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
      ends[count++] = used;
    }
    return used == size ? count : 0;
  }
}
