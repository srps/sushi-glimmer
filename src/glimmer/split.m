// Match the pinned tokenizer's isolated Split before Sushi's byte-level BPE.
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>
#include <stdbool.h>
#include <stdlib.h>

typedef bool (*glimmer_word)(void *ctx, size_t end);

// Strict UTF-8 to UTF-16. Foundation's own UTF-8 decoders drop a leading
// U+FEFF as a byte order mark, which would desynchronize the byte offsets.
static bool decode(const unsigned char *s, size_t n, unichar *out, size_t *units) {
  size_t k = 0;
  for (size_t i = 0; i < n;) {
    unsigned c = s[i];
    size_t len;
    uint32_t cp, min;
    if (c < 0x80) {
      out[k++] = (unichar)c;
      ++i;
      continue;
    } else if (c >= 0xC2 && c <= 0xDF) {
      len = 2, cp = c & 0x1F, min = 0x80;
    } else if (c >= 0xE0 && c <= 0xEF) {
      len = 3, cp = c & 0x0F, min = 0x800;
    } else if (c >= 0xF0 && c <= 0xF4) {
      len = 4, cp = c & 0x07, min = 0x10000;
    } else {
      return false;
    }
    if (n - i < len)
      return false;
    for (size_t j = 1; j < len; ++j) {
      unsigned b = s[i + j];
      if ((b & 0xC0) != 0x80)
        return false;
      cp = (cp << 6) | (b & 0x3F);
    }
    if (cp < min || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
      return false;
    if (cp >= 0x10000) {
      cp -= 0x10000;
      out[k++] = (unichar)(0xD800 + (cp >> 10));
      out[k++] = (unichar)(0xDC00 + (cp & 0x3FF));
    } else {
      out[k++] = (unichar)cp;
    }
    i += len;
  }
  *units = k;
  return true;
}

static size_t utf8_width(unichar u) {
  if (u < 0x80)
    return 1;
  if (u < 0x800)
    return 2;
  if (u >= 0xD800 && u < 0xDC00)
    return 4; // the whole surrogate pair
  if (u >= 0xDC00 && u < 0xE000)
    return 0;
  return 3;
}

// Reports the UTF-8 end offset of each word in order. Returns false for
// invalid UTF-8, a gap in the match sequence, or when `word` refuses.
bool glimmer_split(const char *bytes, size_t size, void *ctx, glimmer_word word) {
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
    if (!pattern)
      return false;
    if (!size)
      return true;
    unichar *units = malloc(size * sizeof(unichar));
    size_t length;
    if (!units || !decode((const unsigned char *)bytes, size, units, &length)) {
      free(units);
      return false;
    }
    // The block reads units directly, so this function owns the buffer.
    NSString *text = [[NSString alloc] initWithCharactersNoCopy:units
                                                         length:length
                                                   freeWhenDone:NO];
    __block bool ok = true;
    __block size_t pos = 0, used = 0;
    [pattern enumerateMatchesInString:text
                              options:0
                                range:NSMakeRange(0, length)
                           usingBlock:^(NSTextCheckingResult *m, NSMatchingFlags flags, BOOL *stop) {
                             NSRange r = m.range;
                             if (r.location != pos || !r.length) {
                               ok = false;
                               *stop = YES;
                               return;
                             }
                             for (; pos < NSMaxRange(r); ++pos)
                               used += utf8_width(units[pos]);
                             if (!word(ctx, used)) {
                               ok = false;
                               *stop = YES;
                             }
                           }];
    text = nil;
    free(units);
    return ok && pos == length && used == size;
  }
}
