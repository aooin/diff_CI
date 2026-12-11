subroutine hcfcalc ( nlev1  , missing, tmp_in, press_in, qhum_in, hgt_in,  &
                     t2m    , psfc   , q2m   , h2m     ,                   &
                     TBM    , BCLH   , BCLP  , TDEF    ,                   &
                     TRAN_H , TRAN_P , TRAN_T,                             &
                     SHDEF_M, LHDEF_M, EADV_M                              )
   implicit none
   integer, intent(in   )                       ::  nlev1
   real(4), intent(in   )                       ::  missing
   real(4), intent(in   ), dimension(nlev1)     ::  tmp_in
   real(4), intent(in   ), dimension(nlev1)     ::  hgt_in
   real(4), intent(in   ), dimension(nlev1)     ::  qhum_in
   real(4), intent(in   ), dimension(nlev1)     ::  press_in
   real(4), intent(in   )                       ::  t2m
   real(4), intent(in   )                       ::  h2m
   real(4), intent(in   )                       ::  q2m
   real(4), intent(in   )                       ::  psfc
   real(4), intent(out  )                       ::  TBM
   real(4), intent(out  )                       ::  BCLH
   real(4), intent(out  )                       ::  BCLP
   real(4), intent(out  )                       ::  TDEF
   real(4), intent(out  )                       ::  TRAN_H
   real(4), intent(out  )                       ::  TRAN_P
   real(4), intent(out  )                       ::  TRAN_T
   real(4), intent(out  )                       ::  SHDEF_M
   real(4), intent(out  )                       ::  LHDEF_M
   real(4), intent(out  )                       ::  EADV_M
   real(4), parameter   ::  p_ref = 1e5 , Lv=2.5e6 , cp=1005.7, R_cp=287.04/1005.7
   real(4), parameter   ::  grav  = 9.81, Rd=287.04
   real(4), parameter   ::  pi    = 4.*atan(1.),  cp_g=cp/grav,  Lv_g=Lv/grav
   real(4), parameter   ::  r2d   = 180./pi
   real(4), parameter   ::  by100 = 1e2
   real(4), parameter   ::  t0    = 273.15, ep=0.622, es0=6.11, a=17.269, b=35.86
   real(4), parameter   ::  onemep= 1.0 - ep

   integer                       ::  zz, cc
   integer                       ::  nlev
   real(4), dimension(nlev1+1)   ::  shdef, lhdef, eadv
   logical, dimension(nlev1+1)   ::  notmissing
   real(4), dimension(nlev1+1)   ::  rhoh
   real(4), dimension(nlev1+1)   ::  allmissing
   real(4), dimension(nlev1+1)   ::  pbar, qdef, qmix, qsat, dpress, qbar, logp, hbar, tbar
   real(4), dimension(nlev1+1)   ::  tmp_k, press, pot_k
   real(4), dimension(nlev1+1)   ::  hgt, qhum, pot_diff

   real(4)                       ::  p_up, t_up, h_up, q_up, p_lo, t_lo, h_lo, q_lo, m_up, m_lo
   real(4)                       ::  pot2m, qbcl
   integer                       ::  i_unsat, i_sat, num_unsat, num_sat

   real(4), dimension(nlev1+1)   ::  eadv_0
   real(4), dimension(nlev1+1)   ::  xaxis, xaxis1, yaxis, yaxis1
   real(4), dimension(nlev1+1)   ::  integral , below
   real(4)                       ::  pbl_p, pbl_qdef
   real(4)                       ::  pthresh, tthresh
   real(4)                       ::  pbl_pot
   integer                       ::  ibot, itop, iafter, ibefore, nbot, ibot0, itop0

   real(4)                       ::  x_hi, x_lo, y_hi, y_lo
   real(4)                       ::  integral0, below0, between0, total, between
   integer                       ::  i_nobuoy, i_buoy, num_nobuoy, num_buoy


      TBM      =   missing
      BCLH     =   missing
      BCLP     =   missing
      TDEF     =   missing
      TRAN_H   =   missing
      TRAN_P   =   missing
      TRAN_T   =   missing
      SHDEF_M  =   missing
      LHDEF_M  =   missing
      EADV_M   =   missing


      if( all(tmp_in  .eq.missing)  .or.  all(qhum_in.eq.missing)   .or.   &
          all(press_in.eq.missing)  .or.  all(hgt_in .eq.missing)   .or.   &
                   t2m.eq.missing   .or.          q2m.eq.missing    .or.   &
                  psfc.eq.missing   .or.          h2m.eq.missing           )  then
          return
      end if

      nlev       =  nlev1 + 1
      tmp_k(2:)  =  tmp_in
      hgt  (2:)  =  hgt_in
      qhum (2:)  =  qhum_in
      press(2:)  =  press_in

      tmp_k(1)   =  t2m
      hgt  (1)   =  h2m
      qhum (1)   =  q2m
      press(1)   =  psfc


      qdef         =  missing
      allmissing   =  missing
      notmissing   =  .false.

      tbar    =  missing
      qbar    =  missing
      dpress  =  missing
      pbar    =  missing
      hbar    =  missing
      logp    =  missing
      qmix    =  missing
      qsat    =  missing
      pot_k   =  missing
      rhoh    =  missing
      pot_diff = missing

      where( press(2:).ge.psfc ) press(2:) = missing


      notmissing =  .not.( press.eq.missing .or. qhum.eq.missing .or. tmp_k.eq.missing .or. hgt.eq.missing )
      tmp_k      =  pack (tmp_k, notmissing, allmissing)
      qhum       =  pack (qhum , notmissing, allmissing)
      press      =  pack (press, notmissing, allmissing)
      hgt        =  pack (hgt  , notmissing, allmissing)


      where( tmp_k.ne.missing .and. press.ne.missing )   pot_k  =  tmp_k * ((p_ref/press))**(R_cp)


      hbar  =  hgt
      pbar  =  press
      tbar  =  tmp_k
      qbar  =  qhum
      where( qhum(1:nlev-1).ne.missing  .and.  press(1:nlev-1).ne.missing  .and. &
             qhum(2:nlev  ).ne.missing  .and.  press(2:nlev  ).ne.missing        )
             qbar(2:nlev)    =  ((qhum(2:nlev  )*log(press(2:nlev  ))  + &
                                  qhum(1:nlev-1)*log(press(1:nlev-1))) / &
                                  log(press(2:nlev)* press(1:nlev-1)))
      endwhere


      if( dpress(1).le.0 ) then
          dpress(1)  =  1.
      else
          dpress(1)  =  (psfc / (Rd * t2m * ((1. + (q2m/ep)) / (1. + q2m)) )) * grav * h2m
      end if
      where( pbar(1:nlev-1).ne.missing  .and.  pbar(2:nlev).ne.missing )
             dpress(2:nlev)  =  press(1:nlev-1) - press(2:nlev)
      endwhere


      where( pbar.ne.missing ) logp = log(pbar)


      where( dpress.ne.missing .and. qbar.ne.missing )
             qmix  =  qbar  * dpress/grav
             rhoh  =  dpress/grav
      endwhere
      do zz = 2,nlev
         if( qmix  (zz).ne.missing .and. qmix  (zz-1).ne.missing ) qmix  (zz)  =  qmix  (zz-1) + qmix  (zz)
         if( rhoh  (zz).ne.missing .and. rhoh  (zz-1).ne.missing ) rhoh  (zz)  =  rhoh  (zz-1) + rhoh  (zz)
      end do


      pbar  =  pbar/1e2
      where( tbar.ne.missing .and. pbar.ne.missing )
         qsat  =  by100*0.01 *(ep* (es0*exp((a*( tbar-t0))/( tbar-b))) ) /  &
                      (pbar-onemep*(es0*exp((a*( tbar-t0))/( tbar-b))))
         qsat  =  qsat/(1.+qsat)
      endwhere
      pbar  =  pbar*1e2


      where( qmix.ne.missing .and. rhoh.ne.missing )
         qmix  =  qmix / rhoh
         qdef  =  qsat - qmix
      endwhere

      where( hbar.ge.10000. )
         qdef  =  -1.
      endwhere


      num_unsat    =   count(qdef.ne.missing .and. qdef.gt.0, DIM = 1)
      if( num_unsat.gt.0 ) then
         i_unsat   =   maxloc( hbar, DIM = 1, MASK = qdef.ne.missing .and. qdef.gt.0 )
      else
         i_unsat   =   0
      end if
      num_sat      =   count(qdef.ne.missing .and. qdef.le.0, DIM = 1)
      if( num_sat.gt.0 ) then
         i_sat     =   minloc( hbar, DIM = 1, MASK = qdef.ne.missing .and. qdef.le.0 )
      else
         i_sat     =   0
      end if

      if( num_unsat.eq.0 ) then
         pot2m  =    (t2m) * ((p_ref/psfc)**(R_cp))  *  (1. + 0.61*qmix(1))
         BCLP   =    psfc
         BCLH   =    h2m
         TBM    =    pot2m
         TDEF   =    0.
         return
      end if


      if( i_sat.gt.1 .and. i_unsat.gt.i_sat )   i_unsat  =  i_sat - 1
      if( i_sat.eq.1 ) then
          cc = 0
          do zz=2,nlev-1
             if( (psfc-pbar(zz))/1e2.gt.100 ) exit

             i_sat  =  minloc( hbar(zz:), DIM = 1, MASK = qdef(zz:).ne.missing .and. qdef(zz:).le.0 )
             cc     =  cc + 1

             if( i_sat.eq.1 ) cycle
             i_sat  =  i_sat + cc
             exit
          end do
          i_unsat   =  i_sat - 1
      end if


      if( i_unsat.eq.0 ) then
         pot2m  =    (t2m) * ((p_ref/psfc)**(R_cp))  *  (1. + 0.61*qmix(1))
         BCLP   =    psfc
         BCLH   =    h2m
         TBM    =    pot2m
         TDEF   =    0.
         return
      end if


      if( i_unsat.eq.0  .or.  i_sat.eq.0 ) then
          return
      end if



      p_up        =  logp(i_sat)
      t_up        =  tbar(i_sat)
      h_up        =  hbar(i_sat)
      q_up        =  qdef(i_sat)
      m_up        =  qmix(i_sat)

      p_lo        =  logp(i_unsat)
      t_lo        =  tbar(i_unsat)
      h_lo        =  hbar(i_unsat)
      q_lo        =  qdef(i_unsat)
      m_lo        =  qmix(i_unsat)

      BCLP  =  exp( p_up - ((p_up-p_lo)/(q_up-q_lo))*q_up )
      BCLH  =     ( h_up - ((h_up-h_lo)/(q_up-q_lo))*q_up )
      qbcl  =     ( m_up - ((m_up-m_lo)/(q_up-q_lo))*q_up )
      TBM   =     ( t_up - ((t_up-t_lo)/(q_up-q_lo))*q_up ) * ((p_ref/BCLP)**(R_cp))

      pot2m  =  (t2m) * ((p_ref/psfc)**(R_cp))  *  (1. + 0.61*qbcl)
      TDEF   =  TBM  - pot2m
      if(TDEF.lt.0) TDEF=0.




      if( TDEF.le.0 ) then
         SHDEF_M    =  0.
         LHDEF_M    =  0.
         EADV_M     =  missing
         TRAN_T     =  missing
         TRAN_P     =  missing
         TRAN_H     =  missing
         return
      end if


      pbl_pot    =  pot2m
      where( pot_k.ne.missing .and. press.ne.missing .and. tmp_k.gt.0 )   pot_diff  =  pbl_pot - pot_k

      num_buoy    =   count(pot_diff.ne.missing .and. pot_diff.gt.0, DIM = 1)
      if( num_buoy.gt.0 ) then
         i_buoy   =   minloc( pbar, DIM = 1, MASK = pot_diff.ne.missing .and. pot_diff.gt.0 )
      else
         i_buoy   =   0
      end if
      num_nobuoy  =   count(pot_diff.ne.missing .and. pot_diff.le.0, DIM = 1)
      if( num_nobuoy.gt.0 ) then
         i_nobuoy =   maxloc( pbar, DIM = 1, MASK = pot_diff.ne.missing .and. pot_diff.le.0 )
      else
         i_nobuoy =   0
      end if

      if( i_nobuoy.eq.0 ) then
          return
      end if

      if( i_nobuoy.eq.1 ) then
          i_nobuoy   =  2
          i_buoy     =  1
      end if

      p_up        =  logp    (i_nobuoy)
      q_up        =  qdef    (i_nobuoy)
      t_up        =  pot_diff(i_nobuoy)
      p_lo        =  logp    (i_buoy)
      q_lo        =  qdef    (i_buoy)
      t_lo        =  pot_diff(i_buoy)

      pbl_p     =  exp( p_up - ((p_up-p_lo)/(t_up-t_lo))*t_up )
      pbl_qdef  =     ( q_up - ((q_up-q_lo)/(t_up-t_lo))*t_up )


      shdef      =  missing
      lhdef      =  missing
      eadv       =  missing
      eadv_0     =  missing


      if( pbl_p.gt.psfc ) pbl_p = psfc - (psfc - press(2))/2.


      xaxis   =   press
      yaxis   =   pot_k
      pthresh =   BCLP
      tthresh =   TBM

      yaxis1  =   missing
      xaxis1  =   missing
      yaxis1(:nlev-1)  =  yaxis(2:nlev)
      xaxis1(:nlev-1)  =  xaxis(2:nlev)

      itop    =   minloc( xaxis1,  DIM = 1, MASK = xaxis1.gt.pthresh .and. xaxis1.ne.missing )
      ibot    =   1
      nbot    =   itop - ibot + 1
      if( psfc.ne.missing )    total   =   (cp_g)  *  tthresh  *  (psfc - pthresh)

      integral  =  0.
      below     =  0.
      if( itop.ge.ibot ) then
         between = (cp_g) * 0.5*(yaxis1(itop)+tthresh) * (xaxis1(itop)-pthresh)
         do zz=ibot,itop
            integral(zz)    =  sum(  (cp_g)  *  0.5*(yaxis(zz:itop)+yaxis1(zz:itop))  *  (xaxis(zz:itop)-xaxis1(zz:itop)) )
            below   (zz+1)  =        (cp_g)  *  yaxis(zz+1)    *  (xaxis(ibot) - xaxis(zz+1))
         end do
      end if


      itop    =   minloc( xaxis1,  DIM = 1,  MASK = xaxis1.gt.pthresh                          .and.  xaxis1.ne.missing )
      if(  all(.not.(xaxis1.gt.pthresh  .and.  xaxis.lt.pbl_p   .and.  xaxis1.ne.missing))  )  then
         ibot =   itop
      else
         ibot =   maxloc( xaxis1,  DIM = 1,  MASK = xaxis1.gt.pthresh  .and.  xaxis.lt.pbl_p   .and.  xaxis1.ne.missing )
      end if
      nbot    =   itop - ibot + 1
      itop0   =   itop
      ibot0   =   ibot


      integral0  =  0.
      below0     =  0.
      if( itop.eq.ibot ) then
          between0  =   (cp_g)  *  0.5*(pbl_pot+tthresh)  *  (pbl_p  -  pthresh)
          below0    =   (cp_g)  *  pbl_pot                *  (psfc   -  pbl_p  )
          if( between0.lt.0 )  between0  =  0.
      else
          between0   =                 (cp_g)  *  0.5*(yaxis1(itop)     + tthresh)            *  (xaxis1(itop)     - pthresh)
          integral0  =   sum(          (cp_g)  *  0.5*(yaxis(ibot:itop) + yaxis1(ibot:itop))  *  &
                                       (xaxis(ibot:itop) - xaxis1(ibot:itop)) )
          between0   =   between0  +  ((cp_g)  *  0.5*(yaxis(ibot)      + pbl_pot)            *  (pbl_p            - xaxis (ibot)))
          below0     =                 (cp_g)  *  pbl_pot                                     *  (psfc             - pbl_p)
      end if

      shdef   =   total  -  integral  -  between  -  below
      where( press.lt.BCLP  .or.  press.eq.missing )   shdef   =   0.
      SHDEF_M   =   total  -  integral0  -  between0  -  below0




      if( pbl_qdef.lt.0 )  pbl_qdef  =  0.00001


      where( qdef .gt.0      .and.  qdef .ne.missing )     lhdef     =   Lv_g  *  qdef  *  dpress
      where( press.lt.BCLP   .or.   press.eq.missing )     lhdef     =   0.
      if( psfc-pbl_p.le.0 ) then
          LHDEF_M   =   Lv_g  *  pbl_qdef  *  (dpress(1))
      else
          LHDEF_M   =   Lv_g  *  pbl_qdef  *  (psfc - pbl_p)
      end if


      where( lhdef  .ne.missing  .and.  shdef  .ne.missing  .and.   &
           ( lhdef  .ne.0        .or.   shdef  .ne.0     ))    eadv    =  atan2( lhdef  , shdef   )  *  r2d
      if   ( LHDEF_M.gt.0        .and.  SHDEF_M.gt.0      )    EADV_M  =  atan2( LHDEF_M, SHDEF_M )  *  r2d


      if( all(eadv.eq.missing) .or. all(eadv.lt.45 .or. eadv.eq.missing) .or. all(eadv.gt.45 .or. eadv.eq.missing) ) then
        TRAN_P  =  missing
        TRAN_T  =  missing
        TRAN_H  =  missing
        return
      end if

      where( eadv.ne. missing )  eadv_0  =  eadv - 45.
      ibefore =  maxloc( hgt, DIM = 1,  MASK = eadv_0.le.0  .and.  eadv_0.ne.missing )
      iafter  =  minloc( hgt, DIM = 1,  MASK = eadv_0.gt.0  .and.  eadv_0.ne.missing )

      if( iafter.eq.0 .or. ibefore.eq.0 ) then
        TRAN_P  =  missing
        TRAN_T  =  missing
        TRAN_H  =  missing
        return
      end if

      x_hi    =  eadv_0(iafter )
      x_lo    =  eadv_0(ibefore)
      y_hi    =  log(press(iafter ))
      y_lo    =  log(press(ibefore))
      TRAN_P  =  exp(  y_hi -  (((y_hi-y_lo)/(x_hi-x_lo)) * x_hi) )

      y_hi    =  pot_k(iafter )
      y_lo    =  pot_k(ibefore)
      TRAN_T  =  y_hi -  (((y_hi-y_lo)/(x_hi-x_lo)) * x_hi)

      y_hi    =  hgt(iafter )
      y_lo    =  hgt(ibefore)
      TRAN_H  =  y_hi -  (((y_hi-y_lo)/(x_hi-x_lo)) * x_hi)


      return


end subroutine hcfcalc

subroutine hcfcalc_grid(nlev, npoint, missing, tmp, press, qhum, hgt, &
                        t2m, psfc, q2m, h2m, outputs)
   implicit none
   integer, intent(in) :: nlev, npoint
   real(4), intent(in) :: missing
   real(4), intent(in), dimension(nlev, npoint) :: tmp, qhum, hgt
   real(4), intent(in), dimension(nlev) :: press
   real(4), intent(in), dimension(npoint) :: t2m, psfc, q2m
   real(4), intent(in) :: h2m
   real(4), intent(out), dimension(10, npoint) :: outputs
   integer :: point

!$omp parallel do default(shared) private(point) schedule(static)
   do point = 1, npoint
      call hcfcalc(nlev, missing, tmp(:, point), press, qhum(:, point), &
                   hgt(:, point), t2m(point), psfc(point), q2m(point), h2m, &
                   outputs(1, point), outputs(2, point), outputs(3, point), &
                   outputs(4, point), outputs(5, point), outputs(6, point), &
                   outputs(7, point), outputs(8, point), outputs(9, point), &
                   outputs(10, point))
   end do
!$omp end parallel do
end subroutine hcfcalc_grid
