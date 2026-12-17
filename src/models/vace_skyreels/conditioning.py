"""Map temporal RGB anchors to the native VACE inactive-video/mask stream."""
def prepare_inputs(request):
    from PIL import Image, ImageOps
    def images(video):
        return [Image.frombytes(f.mode,(f.width,f.height),f.pixels) for f in video.frames] if video else None
    r = request
    video = images(r.source if r.source else r.controls[0].video if r.controls else None)
    mask = images(r.generation_mask)
    if mask is not None:
        mask = [m.point(lambda x:255 if x>=128 else 0) for m in mask]
        video = [Image.composite(Image.new('RGB',v.size,(128,128,128)),v,m) for v,m in zip(video,mask)]
    if r.anchors:
        size = (r.width,r.height)
        if video is None: video = [Image.new('RGB',size,(128,128,128)) for _ in range(r.frame_count)]
        # Native default for a provided control video is an all-white reactive
        # mask. Keep that stream intact; put only anchored RGB frames in inactive.
        if mask is None: mask = [Image.new('L',size,255) for _ in range(r.frame_count)]
        for anchor in r.anchors:
            frame = anchor.image
            image = Image.frombytes('RGB',(frame.width,frame.height),frame.pixels)
            video[anchor.index] = ImageOps.pad(image,size,method=Image.Resampling.LANCZOS,color=(128,128,128))
            mask[anchor.index] = Image.new('L',size,0)
    references = [Image.frombytes('RGB',(f.width,f.height),f.pixels) for f in r.references]
    # Explicit batch dimension: one generated video with N appearance references.
    return video,mask,[references] if references else None
