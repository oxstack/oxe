function dot_f(w,y) result(s) bind(c)
  use iso_c_binding
  integer(c_int8_t), intent(in) :: w(0:83), y(0:255)
  integer(c_int) :: s, j, i, p
  s = 0
  do j=0,15
    p = 16 + 32*(j/8) + 16*mod(j,2)
    do i=0,15
      s = s + ibits(int(w(p+i)),iand(j,6),2)*iand(int(w(j)),15)*int(y(j*16+i))
    end do
  end do
end function

subroutine fold_f(d,x,c,n) bind(c)
  use iso_c_binding
  integer(c_int), value :: n
  real(c_float), intent(inout) :: d(128)
  real(c_float), intent(in) :: x(128,n), c(n)
  call apply_rows(d,x,c)
contains
  subroutine apply_rows(dst,src,weights)
    real(c_float), contiguous, intent(inout) :: dst(:)
    real(c_float), contiguous, intent(in) :: src(:,:), weights(:)
    integer :: r,i
    do r=1,size(weights)
      do i=1,128
        dst(i) = dst(i) + weights(r)*src(i,r)
      end do
    end do
  end subroutine
end subroutine

! Half-block of Q2_0 or a full IQ4_NL block.
function small_f(w,y,iq) result(s) bind(c)
  use iso_c_binding
  integer(c_int8_t), intent(in) :: w(0:*), y(0:31)
  integer(c_int), value :: iq
  integer(c_int), parameter :: lut(0:15)=[-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]
  integer(c_int) :: i,s
  s=0
  if (iq==0) then
    do i=0,31
      s=s+(ibits(int(w(i/4)),2*mod(i,4),2)-1)*int(y(i))
    end do
  else
    do i=0,15
      s=s+lut(ibits(int(w(i)),0,4))*int(y(i))+lut(ibits(int(w(i)),4,4))*int(y(i+16))
    end do
  end if
end function

! One row of one 8x8 repacked superblock. Return the integer terms in
! production fold order. Q4_K has eight scale terms and one minimum.
subroutine packed_f(kind,w,y,row,out) bind(c)
  use iso_c_binding
  integer(c_int8_t), intent(in) :: w(0:*), y(0:255)
  integer(c_int), value :: kind,row
  integer(c_int), intent(out) :: out(0:8)
  integer(c_int) :: g,i,j,p,x,z,b,sc,m,h,l,code,total,ys
  out=0
  select case(kind)
  case(3)
    do g=0,15
      j=g*8+row
      sc=ibits(int(w(16+mod(j,64))),4*(j/64),4)+16*ibits(int(w(80+mod(j,32))),2*(j/32),2)-32
      total=0
      do i=0,15
        p=112+48*(4*(g/4)+row/2)+8*mod(row,2)+mod(i,8)
        x=w(p)
        b=w(p+16)
        z=w(p+32)
        select case(mod(g,4))
        case(0)
          code=ibits(x,5-3*(i/8),3)
        case(1)
          code=ibits(b,5-3*(i/8),3)
        case(2)
          code=ibits(z,5-3*(i/8),3)
        case(3)
          if(i<8) then
            code=ibits(x,0,2)+4*ibits(b,0,1)
          else
            code=ibits(b,1,1)+2*ibits(z,0,2)
          end if
        end select
        total=total+(code-8*ibits(code,2,1))*int(y(g*16+i))
      end do
      out(0)=out(0)+sc*total
    end do
  case(4)
    do g=0,7
      p=32+12*g+mod(row,4)
      sc=ibits(int(w(p)),0,6)
      m=ibits(int(w(p+4)),0,6)
      if(row>=4) then
        sc=ibits(int(w(p+8)),0,4)+16*ibits(int(w(p)),6,2)
        m=ibits(int(w(p+8)),4,4)+16*ibits(int(w(p+4)),6,2)
      end if
      ys=0
      total=0
      do i=0,31
        p=128+64*(4*(g/2)+i/8)+row*8+mod(i,8)
        total=total+ibits(int(w(p)),4*mod(g,2),4)*int(y(32*g+i))
        ys=ys+int(y(32*g+i))
      end do
      out(g)=total*sc
      out(8)=out(8)+ys*m
    end do
  case(6)
    do g=0,15
      total=0
      do i=0,15
        j=g*16+i
        p=8*row+mod(i,8)
        l=144+64*(8*(j/128)+mod(j,64)/8)+p
        h=1168+64*(4*(j/128)+mod(j,32)/8)+p
        code=ibits(int(w(l)),4*mod(j/64,2),4)+16*ibits(int(w(h)),2*mod(j/32,4),2)-32
        total=total+code*int(y(j))
      end do
      out(0)=out(0)+total*int(w(16+8*g+row))
    end do
  end select
end subroutine
