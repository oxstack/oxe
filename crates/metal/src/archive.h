#pragma once
#import <CommonCrypto/CommonDigest.h>
// One archive per complete set of pipelines. Publish only after every
// descriptor succeeds. Concurrent processes may safely race to replace it.
struct OxeMetalArchive {
    id<MTLBinaryArchive> archive=nil;
    NSURL *url=nil;
    bool writing=false;

    void open(id<MTLDevice> dev,NSString *source,MTLCompileOptions *opt,NSString *variant, NSString *prefix) {
        auto process=NSProcessInfo.processInfo;
        auto env=process.environment;
        NSString *root=env[@"XDG_CACHE_HOME"];
        if(!root.length) root=[env[@"HOME"] stringByAppendingPathComponent:@"Library/Caches"];
        if(!root.isAbsolutePath) return;
        auto dir=[NSURL fileURLWithPath:[root stringByAppendingPathComponent:@"oxe/metal"] isDirectory:YES];
        auto fs=NSFileManager.defaultManager;
        if(![fs createDirectoryAtURL:dir withIntermediateDirectories:YES attributes:nil error:nil]) return;

        auto key=[NSMutableString stringWithFormat:@"%@/%@/%@/%@/%lu/%lu/%lu",dev.name,
                  dev.architecture.name,process.operatingSystemVersionString,variant,
                  (unsigned long)opt.mathMode,(unsigned long)opt.mathFloatingPointFunctions,
                  (unsigned long)opt.languageVersion];
        auto macros=opt.preprocessorMacros;
        for(NSString *name in [macros.allKeys sortedArrayUsingSelector:@selector(compare:)])
            [key appendFormat:@"/%@=%@",name,macros[name]];
        [key appendFormat:@"\n%@",source];
        auto bytes=[key dataUsingEncoding:NSUTF8StringEncoding];
        if(!bytes || bytes.length>UINT32_MAX) return;
        unsigned char digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(bytes.bytes,CC_LONG(bytes.length),digest);
        auto name=[NSMutableString stringWithString:prefix];
        for(auto byte:digest) [name appendFormat:@"%02x",byte];
        url=[dir URLByAppendingPathComponent:name];
        auto desc=[MTLBinaryArchiveDescriptor new];
        if([fs fileExistsAtPath:url.path]) {
            desc.url=url;
            archive=[dev newBinaryArchiveWithDescriptor:desc error:nil];
            if(archive) return;
            desc.url=nil;
        }
        archive=[dev newBinaryArchiveWithDescriptor:desc error:nil];
        writing=archive!=nil;
    }

    id<MTLComputePipelineState> pipeline(id<MTLFunction> fn) {
        auto dev=fn.device;
        if(archive) {
            auto desc=[MTLComputePipelineDescriptor new];
            desc.computeFunction=fn;
            auto lookup=[&]() {
                desc.binaryArchives=@[archive];
                return [dev newComputePipelineStateWithDescriptor:desc
                    options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:nil];
            };
            if(!writing) {
                if(auto pipe=lookup()) return pipe;
                // A readable archive can lack a descriptor. Extend the opened
                // archive so earlier hits survive the atomic replacement.
                desc.binaryArchives=nil;
            }
            if([archive addComputePipelineFunctionsWithDescriptor:desc error:nil]) {
                writing=true;
                if(auto pipe=lookup()) return pipe;
            }
            // Unavailable archive or entry. Compile normally for this process.
            archive=nil;
            writing=false;
        }
        return [dev newComputePipelineStateWithFunction:fn error:nil];
    }

    void finish() {
        if(writing) {
            auto temp=[url URLByAppendingPathExtension:NSUUID.UUID.UUIDString];
            if(![archive serializeToURL:temp error:nil] ||
               rename(temp.fileSystemRepresentation,url.fileSystemRepresentation))
                [NSFileManager.defaultManager removeItemAtURL:temp error:nil];
            writing=false;
        }
        archive=nil;
    }
};
